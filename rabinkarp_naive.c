#include <limits.h>

#include "rabinkarp.h"

/*
 * Compute hashes of every length k substring of str of length n
 * and write them to hashes.  Equal substrings have equal hashes.
 */
void
rabinkarp_naive(uint32_t *hashes, const uint8_t *str, size_t n, size_t k)
{
	size_t i;

	if (n < k)
		return;

	for (i = 0; i <= n - k; i++) {
		size_t j;
		uint32_t hash = 0;

		for (j = 0; j < k; j++)
			hash = (hash * SIGMA + str[i + j]);

		hashes[i] = hash;
	}
}
