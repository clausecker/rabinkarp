#ifndef RABINKARP_H
#define RABINKARP_H

#include <stddef.h>
#include <stdint.h>

#define SSHIFT 5
#define SIGMA (uint32_t)((1 << SSHIFT) + 1)

/*
 * Convenience function: compute the hash of a single string.
 */
uint32_t singlehash(const uint8_t *, size_t);

/*
 * For each Rabin-Karp hashing implementation the following parameters
 * are supplied:
 *
 * hashes -- array of n entries (of which n - k + 1 are used) for hashes
 * buf    -- array of n characters to be hashed
 * n      -- buffer length
 * k      -- string length to be hashed
 */
typedef	void rabinkarp_func(uint32_t *, const uint8_t *, size_t, size_t);
rabinkarp_func rabinkarp;

rabinkarp_func rabinkarp_naive, rabinkarp_scalar;
#if __amd64__ || __i386__
rabinkarp_func rabinkarp_avx2;
#endif
#if __arm__ || __aarch64__
rabinkarp_func rabinkarp_neon;
#endif

/* array terminated with NULL pointer entry */
extern const struct rabinkarp_func {
	const char	*name;
	rabinkarp_func	*func;
} rabinkarp_funcs[];

#endif /* RABINKARP_H */
