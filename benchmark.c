#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include "benchmark.h"
#include "rabinkarp.h"

#define DEFAULT_BUFLEN (128 * 1024)
#define DEFAULT_STRLEN 11

static size_t	 nparam = DEFAULT_BUFLEN;
static size_t	 kparam = DEFAULT_STRLEN;
static uint8_t	*buf = NULL;
static uint32_t	*hashes = NULL;

static void
rkbenchmark(struct B *b, void *payload)
{
	long i;

	rabinkarp_func *rkfunc = (rabinkarp_func *)payload;

	b->bytes = nparam;

	for (i = 0; i < b->n; i++)
		rkfunc(hashes, buf, nparam, kparam);
}

static void
run_benchmarks(void)
{
	size_t i;

	buf = malloc(nparam);
	if (buf == NULL) {
		perror("malloc(buf)");
		exit(EXIT_FAILURE);
	}

	hashes = calloc(nparam, sizeof *hashes);
	if (hashes == NULL) {
		perror("calloc(hashes)");
		exit(EXIT_FAILURE);
	}

	arc4random_buf(buf, nparam);

	for (i = 0; rabinkarp_funcs[i].func != NULL; i++)
		runbenchmark(rabinkarp_funcs[i].name, rkbenchmark, rabinkarp_funcs[i].func);

	free(buf);
	buf = NULL;

	free(hashes);
	hashes = NULL;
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
	int ch, res;
	char dummy;

	while (ch = getopt(argc, argv, "k:n:"), ch != EOF)
		switch (ch) {
		case 'k':
			res = sscanf(optarg, "%zu %c", &kparam, &dummy);
			if (res != 1) {
				fprintf(stderr, "can't parse -k argument: %s\n", optarg);
				usage(argv[0]);
			}

			break;

		case 'n':
			res = sscanf(optarg, "%zu %c", &nparam, &dummy);
			if (res != 1) {
				fprintf(stderr, "can't parse -n argument: %s\n", optarg);
				usage(argv[0]);
			}

			break;

		default:
			usage(argv[0]);
		}

	if (nparam < kparam) {
		fprintf(stderr, "buffer length (%zu) must be greater than string length (%zu)\n",
		    nparam, kparam);
		usage(argv[0]);
	}

	printf("buflen: %zu\nstrlen: %zu\n", nparam, kparam);
	preamble();
	run_benchmarks();

	return (EXIT_SUCCESS);
}
