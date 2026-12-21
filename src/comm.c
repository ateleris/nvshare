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
 * Communication primitives for nvshare.
 */

/*
 * Define _GNU_SOURCE before including any header file, as it affects it.
 * In this case, we need it for accept4().
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif /* _GNU_SOURCE */

#include <stdio.h>
#include <errno.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>
#include <inttypes.h>
#include <sys/types.h>
#include <sys/socket.h>
#include <sys/time.h>

#include "comm.h"
#include "common.h"


/* Message types as strings, to be used when printing */
const char *message_type_string[] = {
	[REQ_LOCK] = "REQ_LOCK",
	[LOCK_RELEASED] = "LOCK_RELEASED",
	[SCHED_ON] = "SCHED_ON",
	[SCHED_OFF] = "SCHED_OFF",
	[LOCK_OK] = "LOCK_OK",
	[DROP_LOCK] = "DROP_LOCK",
	[SET_TQ] = "SET_TQ",
	[REGISTER] = "REGISTER",
	[MEM_USAGE] = "MEM_USAGE",
	[SET_PARALLEL] = "SET_PARALLEL",
};


/*
 * Unsigned 64 bit integer generator
 * Source: https://stackoverflow.com/a/33021408
 */
#define IMAX_BITS(m) ((m)/((m)%255+1) / 255%255*8 + 7-86/((m)%255+12))
#define RAND_MAX_WIDTH IMAX_BITS(RAND_MAX)
_Static_assert((RAND_MAX & (RAND_MAX + 1u)) == 0, "RAND_MAX not a Mersenne number");

uint64_t nvshare_generate_id(void) {
	uint64_t r = 0;
	for (int i = 0; i < 64; i += RAND_MAX_WIDTH) {
		r <<= RAND_MAX_WIDTH;
		r ^= (unsigned) rand();
	}
	return r;
}


const char *nvshare_sock_dir(void)
{
	const char *dir = getenv(ENV_NVSHARE_SOCK_DIR);

	return (dir != NULL && *dir != '\0') ? dir : NVSHARE_SOCK_DIR;
}


/* Stores the directory of the nvshare-scheduler socket in dir_path. */
int nvshare_get_scheduler_dir(char *dir_path)
{
	const char *dir = nvshare_sock_dir();
	int ret;

	ret = snprintf(dir_path, NVSHARE_SOCK_PATH_MAX, "%s%s%s", dir,
		       dir[strlen(dir) - 1] == '/' ? "" : "/",
		       NVSHARE_SCHEDULER_SUBDIR);
	if (ret < 0 || (size_t)ret >= NVSHARE_SOCK_PATH_MAX)
		return -1;
	return 0;
}


/* Stores the path to the nvshare-scheduler socket in sock_path. */
int nvshare_get_scheduler_path(char *sock_path)
{
	char dir[NVSHARE_SOCK_PATH_MAX];
	int ret;

	if (nvshare_get_scheduler_dir(dir) != 0)
		return -1;
	ret = snprintf(sock_path, NVSHARE_SOCK_PATH_MAX, "%s/scheduler.sock",
		       dir);
	if (ret < 0 || (size_t)ret >= NVSHARE_SOCK_PATH_MAX)
		return -1;
	return 0;
}


static int nvshare_unix_bind(int *sock, const char *path, int socket_type)
{
	int ret = 0;
	struct sockaddr_un addr;

	if ((*sock = socket(AF_UNIX, socket_type, 0)) < 0) {
		ret = -errno;
		log_info("Failed to create UNIX socket");
		goto out;
	}

	memset(&addr, 0, sizeof(addr));
	addr.sun_family = AF_UNIX;
	ret = strlcpy(addr.sun_path, path, sizeof(addr.sun_path));

	ret = unlink(path);
	if (ret < 0 && errno != ENOENT) {
		log_info("Error deleting existing socket `%s'", path);
		ret = -errno;
		goto out_with_sock;
	}

	ret = bind(*sock, (struct sockaddr *)&addr, sizeof(addr));
	if (ret < 0) {
		ret = -errno;
		log_info("Failed to bind UNIX socket to %s",
			path);
		goto out_with_sock;
	}

	return ret;

out_with_sock:
	close(*sock);
out:
	errno = -ret;
	return -1;
}


static int nvshare_unix_connect(int *sock, const char *path, int socket_type)
{
	struct timeval timeout = { NVSHARE_CONNECT_TIMEOUT_SEC, 0 };
	int ret = 0;
	struct sockaddr_un addr;

	/* Not inherited across exec(), so a child cannot keep it open. */
	if ((*sock = socket(AF_UNIX, socket_type | SOCK_CLOEXEC, 0)) < 0) {
		ret = -errno;
		log_info("Failed to create UNIX socket");
		goto out;
	}

	/* connect() waits while the backlog is full, send() while nobody reads. */
	if (setsockopt(*sock, SOL_SOCKET, SO_SNDTIMEO, &timeout,
		       sizeof(timeout)) != 0) {
		ret = -errno;
		goto out_with_sock;
	}

	memset(&addr, 0, sizeof(addr));
	addr.sun_family = AF_UNIX;
	ret = strlcpy(addr.sun_path, path, sizeof(addr.sun_path));

	ret = connect(*sock, (struct sockaddr *)&addr, sizeof(addr));
	if (ret != 0) {
		ret = -errno;
		log_debug("Failed to connect to UNIX socket at %s", path);
		goto out_with_sock;
	}

	return ret;

out_with_sock:
	close(*sock);
out:
	errno = -ret;
	return -1;
}


int nvshare_bind_and_listen(int *lsock, const char *sock_path)
{
	int bklog = 32;
	int ret = 0;

	ret = nvshare_unix_bind(lsock, sock_path, SOCK_STREAM | SOCK_NONBLOCK);
	if (ret < 0) goto out;

	ret = listen(*lsock, bklog);
	if (ret < 0) {
		ret = -errno;
		close(*lsock);
		goto out;
	}
	/* Should be 0 */
	return ret;
out:
	errno = -ret;
	return -1;
}


int nvshare_connect(int *rsock, const char *rpath)
{
	return RETRY_INTR(nvshare_unix_connect(rsock, rpath, SOCK_STREAM));
}


int nvshare_accept(int lsock, int *rsock)
{
	int sock;
	sock = RETRY_INTR(accept4(lsock, NULL, NULL, SOCK_NONBLOCK));
	if (sock < 0) {
		if (errno == ECONNABORTED)
			log_debug("accept() connection aborted prematurely");
		return -1;
	}

	*rsock = sock;
	return 0;
}


/* Send a message on a non-blocking socket. */
ssize_t nvshare_send_noblock(int rsock, const void *msg_p, size_t count)
{
	return RETRY_INTR(send(rsock, msg_p, count, MSG_NOSIGNAL));
}


/* Receive a message from a non-blocking socket. */
ssize_t nvshare_receive_noblock(int rsock, void *msg_p, size_t count)
{
	/* Clear the message buffer */
	memset(msg_p, 0, count);
	return RETRY_INTR(read(rsock, msg_p, count));
}


/* Send a whole message on a blocking socket, without raising SIGPIPE. */
ssize_t nvshare_send_block(int rsock, const void *msg_p, size_t count)
{
	size_t sent = 0;
	ssize_t ret;

	while (sent < count) {
		ret = RETRY_INTR(send(rsock, (const char *)msg_p + sent,
				      count - sent, MSG_NOSIGNAL));
		if (ret < 0)
			return ret;
		sent += ret;
	}
	return sent;
}


/* Receive a message from a blocking socket. */
int nvshare_receive_block(int rsock, void *msg_p, size_t count)
{
	/* Clear the message buffer */
	memset(msg_p, 0, count);
	return read_whole(rsock, msg_p, count);
}

