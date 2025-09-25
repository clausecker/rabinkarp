#ifndef INTPOW_H
#define INTPOW_H

#include <stdint.h>

/*
 * Compute x**n mod 2**32 by repeated squaring.
 */
static inline
uint32_t uint32pow(uint32_t x, uint32_t n)
{
	uint32_t y = 1;

	while (n > 1) {
		if (n & 1)
			y *= x;

		x *= x;
		n >>= 1;
	}

	return (x * y);
}

#endif /* INTPOW_H */
