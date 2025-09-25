#include "rabinkarp.h"

uint32_t
singlehash(const uint8_t *str, size_t len)
{
	size_t i;
	uint32_t hash;

	for (i = 0; i < len; i++)
		hash = hash * SIGMA + str[i];

	return (hash);
}
