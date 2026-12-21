/*
 * Copyright (c) 2023 Georgios Alexopoulos
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 *
 * The nvshare scheduler.
 */

#include <dirent.h>
#include <pthread.h>
#include <inttypes.h>
#include <sys/stat.h>
#include <sys/epoll.h>
#include <sys/signalfd.h>
#include <sys/timerfd.h>
#include <signal.h>
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <limits.h>
#include <errno.h>

#include "comm.h"
#include "common.h"
#include "utlist.h"
#include "nvshare_types.h"
#include "metrics.h"
#include "pod_identity.h"

#define NVSHARE_DEFAULT_TQ 30
#define ENV_NVSHARE_TQ "NVSHARE_TQ"
#define ENV_NVSHARE_PARALLEL "NVSHARE_PARALLEL"
#define CLIENT_MEM_RESERVE_MIB 1536
#define MEM_MIB_MAX UINT32_MAX

int must_reset_timer;
int quantum_expired;
int parallel_allowed;
int parallel;
pthread_cond_t timer_cv;
int scheduler_on;
int tq;
unsigned int scheduling_round = 0;

struct message out_msg = {0};

char nvscheduler_socket_path[NVSHARE_SOCK_PATH_MAX];

pthread_mutex_t global_mutex;

/* File descriptor for epoll */
int epoll_fd;

/* signalfd for graceful shutdown (SIGTERM/SIGINT) */
int sig_fd;

/* timerfd for the periodic metrics refresh */
int metrics_fd;


struct nvshare_client *clients = NULL;
struct nvshare_client *dead_clients = NULL;
struct nvshare_request *requests = NULL;

void *timer_thr_fn(void *arg __attribute__((unused)));

static void bcast_status(void);
static int send_message(struct nvshare_client *client, struct message *msg_p);
static int receive_message(struct nvshare_client *client, struct message *msg_p);
static void schedule(void);
static void preempt_if_due(void);
static int parse_tq(const char *str, int *newtq);
static int parse_mib(const char *str, uint64_t *mib);
static int register_client(struct nvshare_client *client, const struct message *in_msg);
static int has_registered(struct nvshare_client *client);
static void client_id_as_string(char *buf, size_t buflen, uint64_t id);
static void delete_client(struct nvshare_client *client);
static void insert_req(struct nvshare_client *client);
static void remove_req(struct nvshare_client *client);

static int has_registered(struct nvshare_client *client)
{
	return (client->id != NVSHARE_UNREGISTERED_ID);
}

/* Print an nvshare client ID as a hex string */
static void client_id_as_string(char *buf, size_t buflen, uint64_t id)
{
	if (id == NVSHARE_UNREGISTERED_ID)
		strlcpy(buf, "<UNREGISTERED>", buflen);
	else snprintf(buf, buflen, "%016" PRIx64, id);
}

static void delete_client(struct nvshare_client *client)
{
	int cfd = client->fd;
	char id_str[HEX_STR_LEN(client->id)];


	client_id_as_string(id_str, sizeof(id_str), client->id);
	log_info("Removing client %s", id_str);
	remove_req(client);

	metrics_client_removed(client);

	LL_DELETE(clients, client);

	true_or_exit(epoll_ctl(epoll_fd, EPOLL_CTL_DEL, cfd, NULL) == 0);
	/* See man close(2) for EINTR behavior on Linux */
	if (close(cfd) < 0 && errno != EINTR)
		log_fatal_errno("Failed to close FD %d", cfd);

	client->fd = -1;
	LL_PREPEND(dead_clients, client);
}

static void free_dead_clients(void)
{
	struct nvshare_client *tmp, *c;

	LL_FOREACH_SAFE(dead_clients, c, tmp) {
		LL_DELETE(dead_clients, c);
		free(c);
	}
}

static void insert_req(struct nvshare_client *client)
{
	struct nvshare_request *r;
	LL_FOREACH(requests, r) {
		if (r->client->fd == client->fd) {
			log_warn("Client %016" PRIx64 " has already requested"
				 " the lock", r->client->id);
			return;
		}
	}
	true_or_exit(r = malloc(sizeof *r));
	r->next = NULL;
	r->client = client;
	r->holding = 0;
	r->drop_sent = 0;
	LL_APPEND(requests, r);
	metrics_lock_requested(client);
}

static void remove_req(struct nvshare_client *client)
{
	struct nvshare_request *tmp, *r;
	LL_FOREACH_SAFE(requests, r, tmp) {
		if (r->client->fd == client->fd) {
			LL_DELETE(requests, r);
			free(r);
		}
	}
}



static int register_client(struct nvshare_client *client, const struct message *in_msg)
{
	int ret;
	struct nvshare_client *c;
	uint64_t nvshare_client_id;

	if (has_registered(client)) {
		log_warn("Client %016" PRIx64 " is already registered",
			 client->id);
		return -1;
	}

	if (client->pod_verified < 0) {
		log_warn("Rejecting a client whose process was gone before its"
			 " pod could be determined");
		return -1;
	}
	if (!client->pod_verified) {
		strlcpy(client->pod_name, in_msg->pod_name,
			sizeof(client->pod_name));
		strlcpy(client->pod_namespace, in_msg->pod_namespace,
			sizeof(client->pod_namespace));
	}

again:
	nvshare_client_id = nvshare_generate_id();
	if (nvshare_client_id == NVSHARE_UNREGISTERED_ID) /* Tough luck */
		goto again;
	LL_FOREACH(clients, c) {
		if (c->id == nvshare_client_id) { /* ID clash */
			goto again;
		}
	}

	client->id = nvshare_client_id;

	/*
	 * Inform the client of the current status of our current status, as
	 * well as the ID we generated for it.
	 *
	 * It will henceforth present this ID to interact with us.
	 */
	true_or_exit(snprintf(out_msg.data, 16+1, "%016" PRIx64, nvshare_client_id) == 16);
	out_msg.type = scheduler_on ? SCHED_ON : SCHED_OFF;
	if ((ret = send_message(client, &out_msg)) < 0)
		goto out_with_msg;

out_with_msg:
	/* out_msg is global, so make sure we've zeroed it out */
	memset(&out_msg.data, 0, sizeof(out_msg.data));

	return ret;
}


static void bcast_status(void)
{
	struct nvshare_client *tmp, *c;
	LL_FOREACH_SAFE(clients, c, tmp) {
		if (!has_registered(c)) continue;

		out_msg.type = scheduler_on ? SCHED_ON : SCHED_OFF;
		if (send_message(c, &out_msg) < 0)
			delete_client(c);
	}
}


/*
 * Send a given message to a given client.
 *
 * We are particularly strict and consider the client dead if we encounter any
 * (even possibly recoverable if we were more lenient) error.
 */
static int send_message(struct nvshare_client *client, struct message *msg_p)
{
	ssize_t ret;
	char id_str[HEX_STR_LEN(client->id)];

	client_id_as_string(id_str, sizeof(id_str), client->id);

	ret = nvshare_send_noblock(client->fd, msg_p, sizeof(*msg_p));

	if (ret >= 0 && (size_t)ret < sizeof(*msg_p))/* Partial send */
		return -1;
	else if (ret < 0) {
		if (errno == EAGAIN ||
		    errno == EWOULDBLOCK ||
		    errno == ECONNRESET ||
		    errno == EPIPE) { /* Recoverable errors, but we're strict */
			log_info("Failed to send message to client %s",
				 id_str);
			return -1;
		} else log_fatal("nvshare_send_noblock() failed unrecoverably");
	} else { /* ret == 0 */
		log_info("Sent %s to client %s",
		         message_type_string[msg_p->type], id_str);
	}
	return 0;
}

/*
 * Send a given message to a given client.
 *
 * We are particularly strict and consider the client dead if we encounter any
 * (even possibly recoverable if we were more lenient) error.
 */
static int receive_message(struct nvshare_client *client, struct message *msg_p)
{
	ssize_t ret;
	char id_str[HEX_STR_LEN(client->id)];

	client_id_as_string(id_str, sizeof(id_str), client->id);

	ret = nvshare_receive_noblock(client->fd, msg_p, sizeof(*msg_p));

	if (ret == 0) { /* Client closed the other end of the connection */
		errno = ENOTCONN;
		log_debug("Client %s has closed the connection", id_str);
		return -1;
	} else if (ret > 0 && (size_t)ret < sizeof(*msg_p)) { /* Partial receive */
		return -1;
	} else if (ret < 0) {
		if (errno == EAGAIN ||
		    errno == EWOULDBLOCK ||
		    errno == ECONNRESET ||
		    errno == EPIPE) {
			log_info("Failed to receive message from client %s",
				 id_str);
			return -1;
		} else log_fatal("nvshare_receive_noblock() failed unrecoverably");
	}
	msg_p->pod_name[sizeof(msg_p->pod_name) - 1] = '\0';
	msg_p->pod_namespace[sizeof(msg_p->pod_namespace) - 1] = '\0';
	msg_p->data[sizeof(msg_p->data) - 1] = '\0';
	return 0;
}

static struct nvshare_request *first_waiter(void)
{
	struct nvshare_request *r;

	LL_FOREACH(requests, r) {
		if (!r->holding) return r;
	}
	return NULL;
}


static void start_quantum(void)
{
	scheduling_round++;
	quantum_expired = 0;
	must_reset_timer = 1;
	pthread_cond_broadcast(&timer_cv);
}


static int memory_fits(void)
{
	struct nvshare_client *c;
	uint64_t total = 0, needed = 0;
	int n = 0, fits;

	LL_FOREACH(clients, c) {
		if (!has_registered(c)) continue;
		total = (n++ == 0) ? c->gpu_mem_mib : min(total, c->gpu_mem_mib);
		needed += c->mem_mib + CLIENT_MEM_RESERVE_MIB;
	}
	fits = parallel_allowed && needed <= total;

	if (fits != parallel) {
		parallel = fits;
		if (parallel_allowed)
			log_info("GPU memory of all clients %s (%" PRIu64 " of %"
				 PRIu64 " MiB): %s", fits ? "fits" : "does not fit",
				 needed, total, fits ? "parallel GPU use" :
				 "one client at a time");
		metrics_scheduler_state(scheduler_on, tq, parallel);
	}
	return fits;
}


/*
 * Hand out the GPU lock.
 *
 * The clients that hold the lock are always at the front of the requests
 * list. While the memory of all clients fits on the GPU, every client that
 * asks for the lock gets it. Otherwise only the head of the list holds it,
 * FCFS, and any other holder is asked to give it back.
 */
static void schedule(void)
{
	struct nvshare_request *r;
	int fits;

again:
	fits = memory_fits();
	LL_FOREACH(requests, r) {
		if (r->holding) {
			if (fits || r == requests || r->drop_sent) continue;
			out_msg.type = DROP_LOCK;
		} else {
			if (!fits && requests->holding) break;
			out_msg.type = LOCK_OK;
		}
		if (send_message(r->client, &out_msg) < 0) { /* Client's dead to us */
			delete_client(r->client);
			goto again;
		}
		if (r->holding) {
			r->drop_sent = 1;
			metrics_drop_sent(r->client, METRICS_RELEASE_MEMORY);
		} else {
			r->holding = 1;
			start_quantum();
			metrics_lock_acquired(r->client);
		}
	}
	preempt_if_due();
}


static void preempt_if_due(void)
{
	if (!quantum_expired || requests == NULL || !requests->holding ||
	    requests->drop_sent || first_waiter() == NULL)
		return;

	out_msg.type = DROP_LOCK;
	if (send_message(requests->client, &out_msg) < 0) {
		delete_client(requests->client);
		schedule();
	} else { /* All good */
		requests->drop_sent = 1;
		metrics_drop_sent(requests->client, METRICS_RELEASE_QUANTUM);
	}
}


static int parse_tq(const char *str, int *newtq)
{
	char *endptr;
	long long val;

	errno = 0;
	val = strtoll(str, &endptr, 10);
	if (str == endptr || *endptr != '\0' || errno != 0 ||
	    val <= 0 || val > INT_MAX)
		return -1;
	*newtq = (int)val;
	return 0;
}


static int parse_mib(const char *str, uint64_t *mib)
{
	char *endptr;
	unsigned long long val;

	errno = 0;
	val = strtoull(str, &endptr, 10);
	if (str == endptr || *endptr != '\0' || errno != 0 || *str == '-' ||
	    val > MEM_MIB_MAX)
		return -1;
	*mib = val;
	return 0;
}


/*
 * The timer thread's sole responsibility is to implement the Time Quantum (TQ)
 * notion of nvshare.
 *
 * When a client obtains the GPU lock, the timer resets.
 *
 * When TQ elapses, it sends a DROP_LOCK message to the client that holds the
 * lock, but only if another client is waiting for it. Otherwise the holder
 * keeps the lock until another client requests it.
 */

void *timer_thr_fn(void *arg __attribute__((unused)))
{
	unsigned int round_at_start;
	struct timespec timer_end_ts = {0, 0};
	int ret;

	true_or_exit(pthread_mutex_lock(&global_mutex) == 0);
	while (1) {
		must_reset_timer = 0;
		round_at_start = scheduling_round;
		true_or_exit(clock_gettime(CLOCK_MONOTONIC, &timer_end_ts) == 0);
		timer_end_ts.tv_sec += tq;
remainder:
		ret = pthread_cond_timedwait(&timer_cv, &global_mutex, &timer_end_ts);
		/* Wake up with global_mutex held, can do whatever we want */
		if (ret == ETIMEDOUT) { /* TQ elapsed */
			log_debug("TQ elapsed");
			/*
			 * We use round_at_stat and scheduling_round to enable
			 * us to uniquely order (and by extent identify) every
			 * binding of the GPU lock to a client.
			 *
			 * This ensures we can avoid race conditions in which
			 * the timer wakes up and the lock has changed hands,
			 * thus erroneously sending a DROP_LOCK to the wrong
			 * client.
			 */
			if (round_at_start != scheduling_round) continue;
			quantum_expired = 1;
			preempt_if_due();
		} else if (ret != 0) { /* Unrecoverable error */
			errno = ret;
			log_fatal("pthread_cond_timedwait()");
		} else { /* ret == 0, someone signaled the condvar */
			if (must_reset_timer) continue;
			else goto remainder; /* Spurious wakeup */
		}
	}
}


static void process_msg(struct nvshare_client *client, const struct message *in_msg)
{
	int newtq;
	uint64_t mib;
	char id_str[HEX_STR_LEN(client->id)];

	client_id_as_string(id_str, sizeof(id_str), client->id);

	switch (in_msg->type) {
	case REGISTER:
		log_info("Received %s",
			   message_type_string[in_msg->type]);

		if (register_client(client, in_msg) < 0) delete_client(client);
		else {
			log_info("Registered client %016" PRIx64 " with Pod"
				 " name = %s, Pod namespace = %s", client->id,
				 client->pod_name, client->pod_namespace);
			if (parse_mib(in_msg->data, &client->gpu_mem_mib) != 0)
				log_warn("Client %016" PRIx64 " did not report the"
					 " size of the GPU memory. No parallel GPU"
					 " use while it is connected", client->id);
			metrics_client_registered(client);
			schedule();
		}
		break;

	case SCHED_ON: /* nvsharectl */
		log_info("Received %s from %s",
		   	 message_type_string[in_msg->type], id_str);

		/*
		 * Ensure status actually changed before broadcasting,
		 * otherwise it is a no-op.
		 */
		if (!scheduler_on) {
			scheduler_on = 1;
			log_info("Scheduler turned ON, broadcasting it...");
			bcast_status();
			metrics_scheduler_state(scheduler_on, tq, parallel);
		}
		break;

	case SCHED_OFF: /* nvsharectl */
		log_info("Received %s from %s",
			 message_type_string[in_msg->type], id_str);

		if (scheduler_on) {
			log_info("Scheduler turned OFF, broadcasting it...");
			scheduler_on = 0;
			bcast_status();
			/*
			 * When the scheduler is OFF, every client thinks they
			 * have the lock, so the requests list instantaneously
			 * becomes invalid. Empty it.
			 *
			 * Before emptying, close any hold or wait in progress
			 * so the current lock holder's time is billed (not
			 * silently dropped when their request is freed).
			 */
			metrics_scheduler_state(scheduler_on, tq, parallel);
			struct nvshare_request *tmp, *r;
			LL_FOREACH_SAFE(requests, r, tmp) {
				LL_DELETE(requests, r);
				free(r);
			}
		}
		break;

	case SET_TQ: /* nvsharectl */
		log_info("Received %s from %s",
			 message_type_string[in_msg->type], id_str);

		if (parse_tq(in_msg->data, &newtq) == 0) {
			tq = newtq;
			quantum_expired = 0;
			must_reset_timer = 1;
			pthread_cond_broadcast(&timer_cv); /* Reset timer on TQ change */
			log_info("New TQ = %d", tq);
			metrics_scheduler_state(scheduler_on, tq, parallel);
		}
		else log_info("Failed to parse new TQ from message");
		break;

	case SET_PARALLEL: /* nvsharectl */
		log_info("Received %s from %s",
			 message_type_string[in_msg->type], id_str);

		if (parse_mib(in_msg->data, &mib) == 0 && mib <= 1) {
			parallel_allowed = (int)mib;
			log_info("Parallel GPU use turned %s",
				 parallel_allowed ? "ON" : "OFF");
			schedule();
		}
		else log_info("Failed to parse parallel setting from message");
		break;

	case MEM_USAGE: /* client */
		log_debug("Received %s from %s",
			  message_type_string[in_msg->type], id_str);

		if (!has_registered(client)) {
			delete_client(client);
		} else if (parse_mib(in_msg->data, &mib) == 0) {
			client->mem_mib = mib;
			metrics_client_memory(client);
			schedule();
		}
		else log_info("Failed to parse memory usage from message");
		break;

	case REQ_LOCK: /* client */
		log_info("Received %s from %s",
			 message_type_string[in_msg->type], id_str);

		if (has_registered(client)) {
			if (scheduler_on) {
				insert_req(client);
				schedule();
			}
		} else { /* The client is not registered. Slam the door. */
			delete_client(client);
		}
		break;

	case LOCK_RELEASED: /* From client */
		log_info("Received %s from %s",
			 message_type_string[in_msg->type], id_str);

		if (has_registered(client)) {
			/*
			 * When the scheduler is OFF, LOCK_RELEASED messages
			 * are meaningless. Mostly a sanity check.
			 */
			if (scheduler_on) {
				metrics_lock_released(client);
				remove_req(client);
				schedule();
			}
		} else { /* The client is not registered. Slam the door. */
			delete_client(client);
		}
		break;

	default: /* Unknown message type */
		log_info("Received message of unknown type %d"
			 " from %s", (int)in_msg->type, id_str);
		break;
	}
}

/*
 * Create a socket directory with 711 permissions. chmod() is not affected
 * by the umask and fixes a directory that already exists.
 */
static void make_socket_dir(const char *dir)
{
	if (mkdir(dir, S_IRWXU | S_IXGRP | S_IXOTH) != 0 && errno != EEXIST)
		log_fatal("Could not create socket directory %s", dir);
	if (chmod(dir, S_IRWXU | S_IXGRP | S_IXOTH) != 0)
		log_fatal("chmod() failed for %s", dir);
}

int main(int argc __attribute__((unused)), char *argv[] __attribute__((unused)))
{
	char scheduler_dir[NVSHARE_SOCK_PATH_MAX];
	pthread_t timer_tid;
	struct nvshare_client *client;
	int ret, lsock, rsock, num_fds;
	char *debug_val, *tq_val, *parallel_val;
	pthread_condattr_t timer_cv_attr;
	struct message in_msg = {0};
	struct epoll_event event, events[EPOLL_MAX_EVENTS];

	debug_val = getenv(ENV_NVSHARE_DEBUG);
	if (debug_val != NULL) {
		__debug = 1;
		log_info("nvshare-scheduler started in debug mode");
	} else log_info("nvshare-scheduler started in normal mode");

	/*
	 * Permissions are 711:
	 * - RWX (7) for owner (root because we are under /var/run/)
	 * - X (1) for group (to connect to the socket)
	 * - X (1) for others (to connect to the socket)
	 *
	 * In general, directory permissions work as follows:
	 *
	 * - `r`: Can read the names of files in the directory
	 * - `w`:
	 *    + if also `x`: can create, rename, delete files in the directory
	 *    + if not `x`: nothing
	 * - `x`:
	 *    1. Can access files (read/write to them if individual file
	 *       permissions permit) in the directory
	 *    2. Can read meta-information (permissions, timestamps, size)
	 *       about a file if the file name is known
	 */
	if (nvshare_get_scheduler_dir(scheduler_dir) != 0 ||
	    nvshare_get_scheduler_path(nvscheduler_socket_path) != 0)
		log_fatal("The path of the scheduler socket in %s is too long",
			  nvshare_sock_dir());

	make_socket_dir(nvshare_sock_dir());
	make_socket_dir(scheduler_dir);

	/* TODO: Enable setting this dynamically through an envvar/conffile */
	scheduler_on = 1;
	tq = NVSHARE_DEFAULT_TQ;
	tq_val = getenv(ENV_NVSHARE_TQ);
	if (tq_val != NULL && *tq_val != '\0' && parse_tq(tq_val, &tq) != 0)
		log_fatal("%s must be a positive number of seconds, got '%s'",
			  ENV_NVSHARE_TQ, tq_val);
	log_info("TQ = %d", tq);
	parallel_val = getenv(ENV_NVSHARE_PARALLEL);
	parallel_allowed = parallel_val == NULL || strcmp(parallel_val, "0") != 0;
	parallel = parallel_allowed;
	log_info("Parallel GPU use = %s", parallel_allowed ? "ON" : "OFF");

	/* Seed srand() for generating client IDs */
	srand((unsigned int)(time(NULL)));

	true_or_exit(pthread_mutex_init(&global_mutex, NULL) == 0);
	true_or_exit(pthread_condattr_init(&timer_cv_attr) == 0);
	true_or_exit(pthread_condattr_setclock(&timer_cv_attr, CLOCK_MONOTONIC) == 0);
	true_or_exit(pthread_cond_init(&timer_cv, &timer_cv_attr) == 0);

	metrics_init(scheduler_on, tq, parallel);

	/*
	 * Install a signalfd for SIGTERM/SIGINT. The signals are blocked
	 * process-wide so they are delivered only through signalfd -- this
	 * lets us handle shutdown from the main epoll loop without racing
	 * with the timer thread holding global_mutex.
	 */
	{
		sigset_t mask;
		sigemptyset(&mask);
		sigaddset(&mask, SIGTERM);
		sigaddset(&mask, SIGINT);
		true_or_exit(pthread_sigmask(SIG_BLOCK, &mask, NULL) == 0);
		sig_fd = signalfd(-1, &mask, SFD_CLOEXEC);
		true_or_exit(sig_fd >= 0);
	}

	/* Spawn the timer thread */
	true_or_exit(pthread_create(&timer_tid, NULL, timer_thr_fn, NULL) == 0);

	/* Set up fd for epoll */
	true_or_exit((epoll_fd = epoll_create(1)) >= 0);

	/* Start listening */
	true_or_exit(nvshare_bind_and_listen(&lsock, nvscheduler_socket_path) == 0);


	/* Use the 'fd' field of epoll_data for the listening socket events */
	event.data.fd = lsock;
	event.events = EPOLLIN;
	true_or_exit(epoll_ctl(epoll_fd, EPOLL_CTL_ADD, lsock, &event) == 0);

	/* Register signalfd with epoll for graceful shutdown */
	event.data.fd = sig_fd;
	event.events = EPOLLIN;
	true_or_exit(epoll_ctl(epoll_fd, EPOLL_CTL_ADD, sig_fd, &event) == 0);

	/* Periodic metrics refresh */
	{
		struct itimerspec its = {
			.it_interval = { .tv_sec = METRICS_TICK_SEC },
			.it_value = { .tv_sec = METRICS_TICK_SEC },
		};
		metrics_fd = timerfd_create(CLOCK_MONOTONIC, TFD_CLOEXEC);
		true_or_exit(metrics_fd >= 0);
		true_or_exit(timerfd_settime(metrics_fd, 0, &its, NULL) == 0);
		event.data.fd = metrics_fd;
		event.events = EPOLLIN;
		true_or_exit(epoll_ctl(epoll_fd, EPOLL_CTL_ADD, metrics_fd, &event) == 0);
	}

	/*
	 * According to man unix(7):
	 * On Linux, connecting to a stream socket object requires write
	 * permission on that socket; [...]
	 *
	 * We also need execute permission for the socket directory, to access
	 * the socket file that lies therein.
	 *
	 * Therefore, the minimal permissions for the socket file are 722.
	 */
	if (chmod(nvscheduler_socket_path, S_IRWXU | S_IWGRP| S_IWOTH) != 0)
		log_fatal("chmod() failed for %s", nvscheduler_socket_path);

	out_msg.id = 7331; 

	log_info("nvshare-scheduler listening on %s",
		 nvscheduler_socket_path);

	int shutdown_requested = 0;

	while (!shutdown_requested) {
		num_fds = RETRY_INTR(epoll_wait(epoll_fd, events, EPOLL_MAX_EVENTS, -1));

		/* Since we use an infinite timeout, a non-zero return value
		 * indicates an error
		 */
		if (num_fds < 0) log_fatal("epoll_wait() failed");

		/* ret > 0, we got an event */

		true_or_exit(pthread_mutex_lock(&global_mutex) == 0);

		for (int i = 0; i < num_fds; i++) {
			if (events[i].data.fd == sig_fd) {
				struct signalfd_siginfo si;
				ssize_t r = read(sig_fd, &si, sizeof(si));
				if (r == sizeof(si)) {
					log_info("Received signal %u, shutting down", si.ssi_signo);
				}
				shutdown_requested = 1;
				continue;
			}
			if (events[i].data.fd == metrics_fd) {
				uint64_t expirations;
				if (read(metrics_fd, &expirations, sizeof(expirations)) > 0)
					metrics_tick();
				continue;
			}
			if (events[i].data.fd == lsock) {
				/* New connection. */
				ret = nvshare_accept(events[i].data.fd, &rsock);
				if (ret == 0) { /* OK */
					/* 1. Set up the client struct */
					client = malloc(sizeof(*client));
					client->fd = rsock;
					client->id = NVSHARE_UNREGISTERED_ID;
					client->next = NULL;
					client->gpu_mem_mib = 0;
					client->mem_mib = 0;
					client->pod_verified = pod_identity_of_peer(
						rsock, client->pod_namespace,
						sizeof(client->pod_namespace),
						client->pod_name,
						sizeof(client->pod_name));

					/*
					 * 2. Add new rsock to the epoll
					 *    interest list.
					 *
					 * The epoll_data field of epoll_event
					 * is a union, and we can only use one
					 * field at a time.
					 *
					 * In this case, use void *ptr.
					 *
					 * See man epoll_ctl(2).
					 * */
					event.data.ptr = client;
					event.events = EPOLLIN;
					if (epoll_ctl(epoll_fd, EPOLL_CTL_ADD, rsock, &event) < 0) {
						log_warn("Couldn't add %d to the epoll interest list", rsock);
						close(rsock);
						free(client);
					} else LL_APPEND(clients, client); /* OK */
				} else if (errno != ECONNABORTED && errno != EAGAIN && errno != EWOULDBLOCK)
					log_fatal("accept() failed non-transiently");

			} else { /* Some event other than new connection */
				client = (struct nvshare_client *)events[i].data.ptr;

				if (client->fd < 0) continue;

				/* Check for incoming messages */
				if (events[i].events & EPOLLIN) {
					ret = receive_message(client, &in_msg);
					if (ret < 0) {
						delete_client(client);
						schedule();
					}
					else process_msg(client, &in_msg); /* OK */

				}
				/*
				 * Check for errors after checking for messages,
				 * as nvsharectl sends a message and immediately
				 * closes a connection.
				 */
				else if (events[i].events & (EPOLLERR | EPOLLHUP)) {
					delete_client(client);
					schedule();
				}

			}
		}
		free_dead_clients();
		true_or_exit(pthread_mutex_unlock(&global_mutex) == 0);
	}

	/*
	 * Graceful shutdown (SIGTERM/SIGINT). Publish final metrics so
	 * the current lock holder's accrued hold time is billed rather
	 * than dropped on pod restart / rolling upgrade. Hold global_mutex
	 * across the flush so the timer thread cannot race with us.
	 */
	true_or_exit(pthread_mutex_lock(&global_mutex) == 0);
	metrics_cleanup();
	true_or_exit(pthread_mutex_unlock(&global_mutex) == 0);
	return 0;
}

