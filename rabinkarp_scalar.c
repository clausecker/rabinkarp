#include <assert.h>
#include <stdio.h>
#include <limits.h>

#include "rabinkarp.h"
#include "intpow.h"

/*
 * Compute hashes of every length k substring of str of length n
 * and write them to hashes.  Equal substrings have equal hashes.
 */
void
rabinkarp_scalar(uint32_t *hashes, const uint8_t *str, size_t n, size_t k)
{
	size_t i;
	uint32_t antisigma; /* -SIGMA**k mod PRIME */
	uint32_t hash = 0;

	if (n < k)
		return;

	antisigma = -uint32pow(SIGMA, k);

	for (i = 0; i < k; i++)
		hash = hash * SIGMA + str[i];

	hashes[0] = hash;
	for (i = 0; i < n - k; i++) {
		hash = hash * SIGMA + str[i + k] + antisigma * (uint32_t)str[i];
		hashes[i + 1] = hash;
	}
}
