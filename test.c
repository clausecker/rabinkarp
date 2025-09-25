#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <md5.h>

#include "rabinkarp.h"

/* 32 hex digits plus a NUL byte for MD5 */
#define HASHLEN (2*16 + 1)

#define DEFAULT_BUFLEN (128 * 1024)
#define DEFAULT_STRLEN 11

static int
run_test(const struct rabinkarp_func *rkfunc,
    const uint8_t *buf, uint32_t *hashes, uint32_t *hashes_ref, size_t buflen, size_t strlen)
{
	size_t i, nmismatch = 0;
	char hash[HASHLEN];

	memset(hashes, 0, buflen * sizeof *hashes);
	rkfunc->func(hashes, buf, buflen, strlen);
	MD5Data(hashes, (buflen - strlen + 1) * sizeof *hashes, hash);
	printf("%s(n = %zu, k = %zu): %s (%08lx, %08lx, ...)\n",
	    rkfunc->name, buflen, strlen, hash,
	    (unsigned long)hashes[0], (unsigned long)hashes[1]);

	if (hashes_ref == NULL)
		return (0);

	for (i = 0; i < buflen - strlen + 1; i++) {
		if (hashes[i] == hashes_ref[i])
			continue;

		if (++nmismatch > 8) {
			puts("\t...");
			break;
		}

		printf("\thashes[%zu]: want: %08lx, got: %08lx\n", i,
		    (unsigned long)hashes_ref[i], (unsigned long)hashes[i]);
	}

	return (nmismatch > 0);
}

static int
run_tests(size_t buflen, size_t strlen)
{
	size_t i;
	uint32_t *hashes_ref, *hashes;
	uint8_t *buf;
	int res = 0;

	buf = malloc(buflen);
	if (buf == NULL) {
		perror("malloc(buf)");
		exit(EXIT_FAILURE);
	}

	hashes_ref = calloc(buflen, sizeof *hashes_ref);
	if (hashes_ref == NULL) {
		perror("calloc(hashes_ref)");
		exit(EXIT_FAILURE);
	}

	hashes = calloc(buflen, sizeof *hashes);
	if (hashes == NULL) {
		perror("calloc(hashes)");
		exit(EXIT_FAILURE);
	}

	arc4random_buf(buf, buflen);

	/* generate reference hashes */
	run_test(rabinkarp_funcs + 0, buf, hashes_ref, NULL, buflen, strlen);

	for (i = 1; rabinkarp_funcs[i].func != NULL; i++)
		res |= run_test(rabinkarp_funcs + i, buf, hashes, hashes_ref, buflen, strlen);

	free(hashes);
	free(hashes_ref);
	free(buf);

	return (res);
}

void
usage(const char *argv0)
{
	fprintf(stderr, "usage: %s [-n buflen] [-k strlen]\n", argv0);
	exit(EXIT_FAILURE);
}

int
main(int argc, char *argv[])
{
	size_t buflen = DEFAULT_BUFLEN, strlen = DEFAULT_STRLEN;
	int ch, res;
	char dummy;

	while (ch = getopt(argc, argv, "k:n:"), ch != EOF)
		switch (ch) {
		case 'k':
			res = sscanf(optarg, "%zu %c", &strlen, &dummy);
			if (res != 1) {
				fprintf(stderr, "can't parse -k argument: %s\n", optarg);
				usage(argv[0]);
			}

			break;

		case 'n':
			res = sscanf(optarg, "%zu %c", &buflen, &dummy);
			if (res != 1) {
				fprintf(stderr, "can't parse -n argument: %s\n", optarg);
				usage(argv[0]);
			}

			break;

		default:
			usage(argv[0]);
		}

	if (buflen < strlen) {
		fprintf(stderr, "buffer length (%zu) must be greater than string length (%zu)\n",
		    buflen, strlen);
		usage(argv[0]);
	}

	res = run_tests(buflen, strlen);

	return (res ? EXIT_FAILURE : EXIT_SUCCESS);
}
