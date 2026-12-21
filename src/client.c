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
 * The nvshare client. It implements the nvshare-related logic/threads
 * that we inject into a CUDA application and which manages the interactions
 * with the nvshare scheduler on behalf of the application.
 */


#include <stdio.h>
#include <unistd.h>
#include <stdlib.h>
#include <signal.h>
#include <pthread.h>
#include <inttypes.h>
#include <sys/stat.h>
#include <semaphore.h>
#include <errno.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <string.h>
#include <time.h>

#include "comm.h"
#include "common.h"
#include "client.h"
#include "cuda_defs.h"

#define MEM_REPORT_STEP_MIB 64
#define CAPTURE_WAIT_SEC 5
#define RECONNECT_INTERVAL_SEC 1
#define REGISTER_TIMEOUT_SEC 5
#define UNREACHABLE_WARN_SEC 60

void *client_fn(void *arg __attribute__((unused)));
void *release_early_fn(void *arg __attribute__((unused)));

pthread_t client_tid;
pthread_t release_early_thread_tid;
pthread_mutex_t global_mutex;
pthread_cond_t own_lock_cv;
pthread_cond_t release_early_cv;
sem_t got_initial_sched_status;
CUcontext cuda_ctx;
/*
 * The connection to the scheduler. Only the client thread opens and closes
 * rsock, and only while holding global_mutex, which also serializes every
 * write to it. While connected is 0, scheduler_on is 0 and own_lock is 1:
 * the application uses the GPU freely until the client thread reconnects.
 */
int rsock = -1;
int connected;
int scheduler_on;
int release_early_check_interval = 5;
int own_lock;
int need_lock;
int did_work;
size_t reported_mem_mib;
uint64_t nvshare_client_id;
char nvscheduler_socket_path[NVSHARE_SOCK_PATH_MAX];
struct message register_msg;
time_t next_unreachable_warn; /* Client thread only */


static void cuda_sync_context(void) {
	CUresult cu_err = CUDA_SUCCESS;

	pending_kernel_window = 1;
	cu_err = real_cuCtxSetCurrent(cuda_ctx);
	cuda_driver_check_error(cu_err, CUDA_SYMBOL_STRING(cuCtxSetCurrent));
	cu_err = real_cuCtxSynchronize();
	cuda_driver_check_error(cu_err, CUDA_SYMBOL_STRING(cuCtxSynchronize));
}


static size_t gpu_mem_mib(void)
{
	CUdevice dev;
	size_t bytes;

	if (real_cuDeviceGet == NULL || real_cuDeviceTotalMem == NULL ||
	    real_cuDeviceGet(&dev, 0) != CUDA_SUCCESS ||
	    real_cuDeviceTotalMem(&bytes, dev) != CUDA_SUCCESS)
		return 0;
	return bytes >> 20;
}


static size_t allocated_mem_mib(void)
{
	size_t step = (size_t)MEM_REPORT_STEP_MIB MiB;

	return (sum_allocated + step - 1) / step * MEM_REPORT_STEP_MIB;
}


/*
 * The scheduler is gone. Use the GPU freely, as when the scheduler is off,
 * until the client thread has reconnected. Called with global_mutex held.
 */
static void lose_scheduler(void)
{
	if (connected) {
		log_warn("Lost the connection to nvshare-scheduler, using the GPU"
			 " without it until it is back");
		connected = 0;
		/* Wakes the client thread up if it is waiting for a message. */
		shutdown(rsock, SHUT_RDWR);
	}
	scheduler_on = 0;
	own_lock = 1;
	need_lock = 0;
	true_or_exit(pthread_cond_broadcast(&own_lock_cv) == 0);
}


/* Called with global_mutex held. */
static int send_to_scheduler(enum message_type type, const char *data)
{
	struct message msg = {0};

	msg.type = type;
	msg.id = nvshare_client_id;
	if (data != NULL)
		strlcpy(msg.data, data, sizeof(msg.data));
	if (!connected ||
	    nvshare_send_block(rsock, &msg, sizeof(msg)) != sizeof(msg)) {
		lose_scheduler();
		return -1;
	}
	return 0;
}


static void send_mem_usage(size_t mib)
{
	char data[MSG_DATA_LEN];

	snprintf(data, sizeof(data), "%zu", mib);
	if (send_to_scheduler(MEM_USAGE, data) != 0)
		return;
	log_debug("Sent %s (%zu MiB)", message_type_string[MEM_USAGE], mib);
	reported_mem_mib = mib;
}


void report_mem_growth(void)
{
	size_t mib;

	true_or_exit(pthread_mutex_lock(&global_mutex) == 0);
	mib = allocated_mem_mib();
	if (mib > reported_mem_mib) send_mem_usage(mib);
	true_or_exit(pthread_mutex_unlock(&global_mutex) == 0);
}


static int wait_for_captures(void)
{
	struct timespec deadline;
	int ret = 0;

	true_or_exit(clock_gettime(CLOCK_REALTIME, &deadline) == 0);
	deadline.tv_sec += CAPTURE_WAIT_SEC;
	while (active_captures > 0 && own_lock == 1 && ret == 0)
		ret = pthread_cond_timedwait(&capture_cv, &capture_mutex,
					     &deadline);
	true_or_exit(ret == 0 || ret == ETIMEDOUT);

	return active_captures == 0;
}


/*
 * Only returns if the client has the GPU lock or if the scheduler is off.
 */
void continue_with_lock(void)
{
	CUresult cu_err = CUDA_SUCCESS;
	static int cuda_ctx_ok = 0;

	true_or_exit(pthread_mutex_lock(&global_mutex) == 0);
	if (cuda_ctx_ok == 0) {
		cu_err = real_cuCtxGetCurrent(&cuda_ctx);
		cuda_driver_check_error(cu_err,
				        CUDA_SYMBOL_STRING(cuCtxGetCurrent));
		if (cu_err != CUDA_SUCCESS) {
			log_fatal("Can't get app's CUDA context!");
		}
		cuda_ctx_ok = 1;
	}
	while (own_lock == 0) {
		/*
		 * The application may comprise multiple threads. We must
		 * request the lock only once on behalf of the whole app.
		 */
		if (need_lock == 0) {
			need_lock = 1;
			if (send_to_scheduler(REQ_LOCK, NULL) != 0)
				continue; /* Lost the scheduler, own_lock is 1 */
		}

		true_or_exit(pthread_cond_wait(&own_lock_cv, &global_mutex) == 0);
	}

	/* We did something. Reset the early release timer. */
	did_work = 1;
	true_or_exit(pthread_cond_broadcast(&release_early_cv) == 0);

	true_or_exit(pthread_mutex_unlock(&global_mutex) == 0);
}


/* We use the HOSTNAME environment variable to read the Kubernetes pod name,
 * when we are running on Kubernetes.
 *
 * Only called if we've detected that we're actually running on Kubernetes.
 */
static void read_pod_name(char *pod_name, size_t size)
{
	char *env_hostname = "HOSTNAME";
	char *value;


	value = getenv(env_hostname);
	if (value != NULL) {
		if (strlcpy(pod_name, value, size) >= size)
			log_warn("Pod name is longer than %zu"
				 " characters. Truncating it.", size);
	} else {
		log_debug("Environment variable %s is not set, defaulting to"
			  " \"none\"", env_hostname);
		strlcpy(pod_name, "none", size);
	}
}


/*
 * The namespace of a Pod is accessible by default on Kubernetes through a
 * certain mounted volume:
 *
 * https://stackoverflow.com/a/42449618
 *
 * It's our best shot, so why not take it?
 */
static void read_pod_namespace(char *pod_namespace, size_t size)
{
	char *k8s_pod_ns_file = "/var/run/secrets/kubernetes.io/serviceaccount/namespace";
	FILE *fp;


	fp = fopen(k8s_pod_ns_file, "r");
	if (!fp) {
		log_warn("Couldn't open file %s to read Pod namespace",
			 k8s_pod_ns_file);
		goto out_ns_none;
	} else {
		if (!fgets(pod_namespace, size, fp)) {
			log_warn("Couldn't read the Pod namespace from %s",
				 k8s_pod_ns_file);
			true_or_exit(fclose(fp) == 0);
			goto out_ns_none;
		}
	}

	true_or_exit(fclose(fp) == 0);
	return;

out_ns_none:
	strlcpy(pod_namespace, "none", size);
}


/*
 * Spawn all nvshare-related threads, bootstrap the client.
 *
 * In more detail:
 * 1. Initialize all locking primitives
 * 2. Create the client thread.
 * 3. Create the early releaser thread.
 */
void initialize_client(void)
{
	scheduler_on = 0;
	cuda_ctx = NULL;
	own_lock = 1; /* Until the client thread has registered */
	need_lock = 0;

	true_or_exit(pthread_cond_init(&own_lock_cv, NULL) == 0);
	true_or_exit(pthread_cond_init(&release_early_cv, NULL) == 0);
	true_or_exit(pthread_mutex_init(&global_mutex, NULL) == 0);
	true_or_exit(sem_init(&got_initial_sched_status, 0, 0) == 0);

	/* Client thread. */
	true_or_exit(pthread_create(&client_tid, NULL, client_fn, NULL) == 0);

	/* Ensure the client thread has received the initial scheduler status */
	true_or_exit(RETRY_INTR(sem_wait(&got_initial_sched_status)) == 0);

	true_or_exit(pthread_create(&release_early_thread_tid, NULL,
		     release_early_fn, NULL) == 0);
}


/*
 * Connect to the scheduler and register. Returns the socket, or -1. Touches
 * no shared state, so it runs without global_mutex.
 */
static int register_with_scheduler(struct message *reply, uint64_t *id)
{
	struct timeval timeout = { REGISTER_TIMEOUT_SEC, 0 };
	struct timeval no_timeout = { 0, 0 };
	int sock, err;

	if (nvshare_connect(&sock, nvscheduler_socket_path) != 0)
		return -1;
	errno = EPROTO; /* Reported for a short or unexpected reply */
	if (setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &timeout,
		       sizeof(timeout)) != 0 ||
	    nvshare_send_block(sock, &register_msg, sizeof(register_msg)) !=
		       sizeof(register_msg) ||
	    nvshare_receive_block(sock, reply, sizeof(*reply)) !=
		       sizeof(*reply) ||
	    (reply->type != SCHED_ON && reply->type != SCHED_OFF) ||
	    sscanf(reply->data, "%" SCNx64, id) != 1 ||
	    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &no_timeout,
		       sizeof(no_timeout)) != 0) {
		err = errno;
		log_debug("Registering with nvshare-scheduler failed");
		close(sock);
		errno = err;
		return -1;
	}
	log_debug("Received %s", message_type_string[reply->type]);
	return sock;
}


static time_t monotonic_sec(void)
{
	struct timespec now;

	true_or_exit(clock_gettime(CLOCK_MONOTONIC, &now) == 0);
	return now.tv_sec;
}


/*
 * Without the directory of the socket the scheduler can never be reached, so
 * fail instead of running unscheduled for good. A scheduler that is down is
 * waited for, with a warning every UNREACHABLE_WARN_SEC.
 */
static void scheduler_unreachable(int first, int err)
{
	char dir[NVSHARE_SOCK_PATH_MAX];
	struct stat st;

	if (first) {
		true_or_exit(nvshare_get_scheduler_dir(dir) == 0);
		if (stat(dir, &st) != 0 || !S_ISDIR(st.st_mode))
			log_fatal("%s does not exist: the pod was allocated by an"
				  " older nvshare device plugin and must be"
				  " recreated, or NVSHARE_SOCK_DIR is wrong", dir);
	}
	if (first || monotonic_sec() >= next_unreachable_warn) {
		log_warn("Cannot reach nvshare-scheduler at %s (%s), using the"
			 " GPU without it until it is reachable",
			 nvscheduler_socket_path, strerror(err));
		next_unreachable_warn = monotonic_sec() + UNREACHABLE_WARN_SEC;
	}
}


/*
 * Register with the scheduler and start using the new connection. The memory
 * report goes out before any REQ_LOCK can, so a scheduler that restarted
 * knows the memory of the client before it hands it the lock.
 */
static void connect_to_scheduler(int first)
{
	struct message reply;
	uint64_t id;
	int sock, sync = 0;

	sock = register_with_scheduler(&reply, &id);
	if (sock < 0) {
		scheduler_unreachable(first, errno);
		return;
	}

	/*
	 * As before a lock release, finish the work submitted without the
	 * scheduler, so that the next holder of the lock has the GPU alone.
	 */
	if (reply.type == SCHED_ON) {
		true_or_exit(pthread_mutex_lock(&capture_mutex) == 0);
		sync = wait_for_captures();
	}
	true_or_exit(pthread_mutex_lock(&global_mutex) == 0);
	if (sync && cuda_ctx != NULL)
		cuda_sync_context();
	rsock = sock;
	connected = 1;
	nvshare_client_id = id;
	need_lock = 0;
	scheduler_on = (reply.type == SCHED_ON);
	own_lock = !scheduler_on;
	reported_mem_mib = 0;
	if (allocated_mem_mib() > 0)
		send_mem_usage(allocated_mem_mib());
	true_or_exit(pthread_mutex_unlock(&global_mutex) == 0);
	if (reply.type == SCHED_ON)
		true_or_exit(pthread_mutex_unlock(&capture_mutex) == 0);

	if (first) log_info("Successfully initialized nvshare GPU");
	else log_info("Reconnected to nvshare-scheduler");
	log_info("Client ID = %016" PRIx64, id);
}


/* Called by the client thread with global_mutex held. */
static void close_connection(void)
{
	lose_scheduler();
	true_or_exit(close(rsock) == 0 || errno == EINTR);
	rsock = -1;
	next_unreachable_warn = monotonic_sec() + UNREACHABLE_WARN_SEC;
}


/* The nvshare client main thread.
 *
 * Does the following:
 * 1. Registers client to the nvshare-scheduler
 * 2. Listens for messages from the nvshare-scheduler on a persistent connection
 * 3. Reconnects and registers again when the connection breaks, for example
 *    because the scheduler restarted
 */
void *client_fn(void *arg __attribute__((unused)))
{
	struct message in_msg;
	CUresult cu_err = CUDA_SUCCESS;
	size_t gpu_mib;
	int captures_ended;

	/*
	 * Block every signal for this thread. We want the main thread of the
	 * application to catch all signals.
	 */
	sigset_t signal_set;
	true_or_exit(sigfillset(&signal_set) == 0);
	true_or_exit(pthread_sigmask(SIG_SETMASK, &signal_set, NULL) == 0);

	cu_err = real_cuInit(0);
	cuda_driver_check_error(cu_err, CUDA_SYMBOL_STRING(cuInit));
	if (cu_err != CUDA_SUCCESS)
		log_fatal("cuInit failed when initializing client");

	if (getenv("KUBERNETES_SERVICE_HOST")) {
		read_pod_namespace(register_msg.pod_namespace, sizeof(register_msg.pod_namespace));
		read_pod_name(register_msg.pod_name, sizeof(register_msg.pod_name));
	} else {
		strlcpy(register_msg.pod_namespace, "none", sizeof(register_msg.pod_namespace));
		strlcpy(register_msg.pod_name, "none", sizeof(register_msg.pod_name));
	}

	log_debug("NVSHARE_POD_NAME = %s", register_msg.pod_name);
	log_debug("NVSHARE_POD_NAMESPACE = %s", register_msg.pod_namespace);

	true_or_exit(nvshare_get_scheduler_path(nvscheduler_socket_path) == 0);

	register_msg.type = REGISTER;
	gpu_mib = gpu_mem_mib();
	if (gpu_mib > 0)
		snprintf(register_msg.data, sizeof(register_msg.data), "%zu", gpu_mib);
	else log_warn("Could not determine the size of the GPU memory");

	connect_to_scheduler(1);
	true_or_exit(sem_post(&got_initial_sched_status) == 0);

	while (1) {
		/* Only this thread changes rsock, so it can read it unlocked. */
		if (rsock < 0) {
			sleep(RECONNECT_INTERVAL_SEC);
			connect_to_scheduler(0);
			continue;
		}

		if (nvshare_receive_block(rsock, &in_msg, sizeof(in_msg)) != sizeof(in_msg)) {
			true_or_exit(pthread_mutex_lock(&global_mutex) == 0);
			close_connection();
			true_or_exit(pthread_mutex_unlock(&global_mutex) == 0);
			continue;
		}
		true_or_exit(pthread_mutex_lock(&global_mutex) == 0);

		/* Another thread found the connection broken: drain it. */
		if (!connected) {
			true_or_exit(pthread_mutex_unlock(&global_mutex) == 0);
			continue;
		}

		switch (in_msg.type) {
		case LOCK_OK:
			log_debug("Received %s", message_type_string[in_msg.type]);

			need_lock = 0;
			own_lock = 1;
			did_work = 1; /* Restart the early release timer to avoid race */
			true_or_exit(pthread_cond_broadcast(&own_lock_cv) == 0);
			true_or_exit(pthread_cond_broadcast(&release_early_cv) == 0);

			break;
		case DROP_LOCK:
			log_debug("Received %s", message_type_string[in_msg.type]);

			if (own_lock == 1) { /* Sanity check */
				true_or_exit(pthread_mutex_unlock(&global_mutex) == 0);
				true_or_exit(pthread_mutex_lock(&capture_mutex) == 0);
				captures_ended = wait_for_captures();
				true_or_exit(pthread_mutex_lock(&global_mutex) == 0);
				/* Another thread may have lost the scheduler meanwhile. */
				if (own_lock == 1 && scheduler_on) {
					own_lock = 0; /* Block work submission */
					if (captures_ended)
						cuda_sync_context(); /* Ensure all submitted work done */
					else log_warn("A stream capture is still"
						      " open, releasing the GPU"
						      " lock without waiting for"
						      " submitted work");
					if (send_to_scheduler(LOCK_RELEASED, NULL) == 0)
						log_debug("Sent %s", message_type_string[LOCK_RELEASED]);
				}
				true_or_exit(pthread_mutex_unlock(&capture_mutex) == 0);
			}

			break;
		case SCHED_ON:
			log_debug("Received %s", message_type_string[in_msg.type]);

			if (!scheduler_on) { /* WAS OFF, NOW ON */
				log_debug("Scheduler status changed to ON");
				scheduler_on = 1;
				need_lock = 0;
				own_lock = 0;
			} else log_debug("Scheduler status did not change, doing nothing");

			break;
		case SCHED_OFF:
			log_debug("Received %s", message_type_string[in_msg.type]);

			if (scheduler_on) { /* WAS ON, NOW OFF */
				log_debug("Scheduler status changed to OFF");
				scheduler_on = 0;
				own_lock = 1;
				need_lock = 0;
				true_or_exit(pthread_cond_broadcast(&own_lock_cv) == 0);
			}
			break;

		default:
			log_warn("Unknown message type (%d)",
				 (int)in_msg.type);
			break;
		}
		
		/* Done with this messsage */
		true_or_exit(pthread_mutex_unlock(&global_mutex) == 0);

	}
}


/*
 * Called when the client has not submitted any new work to the GPU within
 * the last interval.
 *
 * However, it could be the case that the client has already submitted enough
 * work on the GPU to keep it busy and doesn't need to submit more for now.
 *
 * Since "doing work" means keeping the GPU busy, we use NVML to get the GPU
 * utilization rate and deduce whether the client is actually idle or not.
 *
 * A busy GPU does not mean that we are the ones keeping it busy, as other
 * clients can hold the lock at the same time as us. In that case, or if NVML
 * fails, check our own CUDA context.
 */
static int is_idle(nvmlDevice_t nvml_dev)
{
	struct timespec cuda_sync_start_time = {0, 0};
	struct timespec cuda_sync_complete_time = {0, 0};
	struct timespec cuda_sync_duration = {0, 0};
	unsigned int elapsed_ms;
	nvmlReturn_t nvml_ret;
	nvmlUtilization_t nvml_util;

	if (nvml_ok) {
		nvml_ret = real_nvmlDeviceGetUtilizationRates(nvml_dev, &nvml_util);
		if (nvml_ret != NVML_SUCCESS) {
			/*
			 * Don't consider NVML failing a fatal thing.
			 *
			 * However, this is a bad thing to happen, because if
			 * we've reached this point then we've found the NVML
			 * symbols, which indicates a deeper error.
			 */
			log_warn("nvmlInit failed with %d", (int)nvml_ret);
			nvml_ok = 0; /* Stop using NVML */
			return 0;
		}
		log_debug("GPU Utilization = %u %%", nvml_util.gpu);
		if (nvml_util.gpu == 0) return 1;
	}

	/*
	 * The idea is the following:
	 *
	 * Check if cuCtxSynchronize() takes more than 100 ms.
	 *
	 * This is an empirical threshold above which we consider that we've
	 * been doing work on the GPU for the past interval instead of being
	 * idle.
	 */
	true_or_exit(clock_gettime(CLOCK_MONOTONIC, &cuda_sync_start_time) == 0);
	cuda_sync_context();
	true_or_exit(clock_gettime(CLOCK_MONOTONIC, &cuda_sync_complete_time) == 0);
	timespecsub(&cuda_sync_complete_time, &cuda_sync_start_time, &cuda_sync_duration);

	elapsed_ms = ((unsigned int)cuda_sync_duration.tv_sec * 1000)
		     + (cuda_sync_duration.tv_nsec / 1000000);
	if (elapsed_ms >= 100) {
		log_debug("Early release timer elapsed but we are not idle");
		return 0;
	}
	return 1;
}


void *release_early_fn(void *arg __attribute__((unused)))
{
	struct timespec timer_end_ts = {0, 0};
	int ret;
	nvmlReturn_t nvml_ret;
	nvmlDevice_t nvml_dev;

	/*
	 * Block every signal for this thread. We want the main thread of the
	 * application to catch all signals.
	 */
	sigset_t signal_set;
	true_or_exit(sigfillset(&signal_set) == 0);
	true_or_exit(pthread_sigmask(SIG_SETMASK, &signal_set, NULL) == 0);

	if (nvml_ok) {
		nvml_ret = real_nvmlInit();
		if (nvml_ret != NVML_SUCCESS) {
			log_warn("nvmlInit failed with %d", (int)nvml_ret);
			goto check_nvml_ret;
		}
		nvml_ret = real_nvmlDeviceGetHandleByIndex(0, &nvml_dev);
		if (nvml_ret != NVML_SUCCESS) {
			log_warn("nvmlDeviceGetHandleByIndex returned %d",
				 (int)nvml_ret);
		}
check_nvml_ret:
		if (nvml_ret != NVML_SUCCESS) nvml_ok = 0;
	}
	true_or_exit(pthread_mutex_lock(&global_mutex) == 0);

	while (1) {
		did_work = 0;
		true_or_exit(clock_gettime(CLOCK_REALTIME, &timer_end_ts) == 0);
		timer_end_ts.tv_sec += release_early_check_interval;
wait_remainder:
		ret = pthread_cond_timedwait(&release_early_cv, &global_mutex,
			                     &timer_end_ts);
		/* We've locked global_mutex */
		if (ret == ETIMEDOUT) {
			if (allocated_mem_mib() != reported_mem_mib)
				send_mem_usage(allocated_mem_mib());
			if (!scheduler_on || !own_lock) continue;
			if (did_work) {
				did_work = 0;
				continue;
			}
			if (pthread_mutex_trylock(&capture_mutex) != 0) continue;
			if (active_captures == 0 && is_idle(nvml_dev)) {
				/* IDLE */
				log_debug("Releasing the lock early due to inactivity");
				if (send_to_scheduler(LOCK_RELEASED, NULL) == 0) {
					own_lock = 0;
					log_debug("Sent %s", message_type_string[LOCK_RELEASED]);
				}
				true_or_exit(pthread_cond_broadcast(&capture_cv) == 0);
			}
			true_or_exit(pthread_mutex_unlock(&capture_mutex) == 0);
		} else if (ret != 0) { /* BAD */
			errno = ret;
			log_fatal_errno("pthread_cond_timedwait() failed");
		} else { /* Condition variable was signaled */
			if (did_work) continue;
			else goto wait_remainder; /* Spurious wakeup */
		}
	}
}

