#if __amd64__ || __i386__

#include <assert.h>
#include <immintrin.h>
#include <stdalign.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "rabinkarp.h"
#include "intpow.h"

#define SIGMA4 (SIGMA * SIGMA * SIGMA * SIGMA)
#define SIGMA8 (SIGMA4 * SIGMA4)
#define SIGMA16 (SIGMA8 * SIGMA8)

static const alignas(__m256i) uint8_t sigma0[32] = {
	SIGMA, 1, SIGMA, 1, SIGMA, 1, SIGMA, 1,
	SIGMA, 1, SIGMA, 1, SIGMA, 1, SIGMA, 1,
	SIGMA, 1, SIGMA, 1, SIGMA, 1, SIGMA, 1,
	SIGMA, 1, SIGMA, 1, SIGMA, 1, SIGMA, 1,
};

static const alignas(__m256i) uint16_t sigma1[16] = {
	SIGMA*SIGMA, 1, SIGMA*SIGMA, 1,
	SIGMA*SIGMA, 1, SIGMA*SIGMA, 1,
	SIGMA*SIGMA, 1, SIGMA*SIGMA, 1,
	SIGMA*SIGMA, 1, SIGMA*SIGMA, 1,
};

/* get the first four characters for each hash, for hashes of 5..8 character strings */
#define shuf3  shuflos[2]
static const alignas(__m256i) uint8_t shuflos[4][32] = {
	{
		-1, -1, -1, 0,  -1, -1, -1, 1,  -1, -1, -1, 2,  -1, -1, -1, 3,
		-1, -1, -1, 4,  -1, -1, -1, 5,  -1, -1, -1, 6,  -1, -1, -1, 7,
	}, {
		-1, -1, 0, 1,  -1, -1, 1, 2,  -1, -1, 2, 3,  -1, -1, 3, 4,
		-1, -1, 4, 5,  -1, -1, 5, 6,  -1, -1, 6, 7,  -1, -1, 7, 8,
	}, {
		-1, 0, 1, 2,  -1, 1, 2, 3,  -1, 2, 3, 4,  -1, 3, 4, 5,
		-1, 4, 5, 6,  -1, 5, 6, 7,  -1, 6, 7, 8,  -1, 7, 8, 9,
	}, {
		0, 1, 2, 3,  1, 2, 3, 4,  2, 3, 4, 5,  3, 4, 5, 6,
		4, 5, 6, 7,  5, 6, 7, 8,  6, 7, 8, 9,  7, 8, 9, 10,
	}
};

/* get four character infixes, starting at the given offset */
#define shuflo (shufs + 4*0)
#define shufhi (shufs + 4*4)
static const alignas(4) uint8_t shufs[52] = {
	 0,  1,  2,  3,   1,  2,  3,  4,   2,  3,  4,  5,   3,  4,  5,  6,
	 4,  5,  6,  7,   5,  6,  7,  8,   6,  7,  8,  9,   7,  8,  9, 10,
	 8,  9, 10, 11,   9, 10, 11, 12,  10, 11, 12, 13,  11, 12, 13, 14,
	12, 13, 14, 15,
};

/* get hashes for every pair of characters */
static const alignas(__m128i) uint8_t shuf2[16] = {
	 0,  1,  1,  2,   2,  3,  3,  4,   4,  5,  5,  6,   6,  7,  7,  8,
};

static const alignas(8) uint8_t iota[8] = {
	0, 1, 2, 3, 4, 5, 6, 7
};

static void	rabinkarp_1(uint32_t *, const uint8_t *, size_t, size_t);
static void	rabinkarp_2(uint32_t *, const uint8_t *, size_t, size_t);
static void	rabinkarp_34(uint32_t *, const uint8_t *, size_t, size_t, const uint8_t[static 32]);
static void	rabinkarp_5678(uint32_t *, const uint8_t *, size_t, size_t);
static void	rabinkarp_9_12(uint32_t *, const uint8_t *, size_t, size_t);
static void	rabinkarp_12_15(uint32_t *, const uint8_t *, size_t, size_t);
static void	rabinkarp_16(uint32_t *, const uint8_t *, size_t, size_t);
static void	rabinkarp_17_24(uint32_t *, const uint8_t *, size_t, size_t);
static void	rabinkarp_25_32(uint32_t *, const uint8_t *, size_t, size_t);
static void	rabinkarp_long(uint32_t *, const uint8_t *, size_t, size_t);

/*
 * Compute hashes of the eight character strings starting at str, use
 * perm to permute str[0..15] into eight groups of 4 characters each.
 * src must hold 16 characters broadcast to the two lanes of the register.
 */
static __m256i
hash_four_mm(__m256i src, const uint8_t perm[static 32])
{
	__m256i hash;

	hash = _mm256_shuffle_epi8(src, _mm256_loadu_si256((const __m256i *)perm));
	hash = _mm256_maddubs_epi16(hash, _mm256_load_si256((const __m256i *)sigma0));
	hash = _mm256_madd_epi16(hash, _mm256_loadu_si256((const __m256i *)sigma1));

	return (hash);
}

/*
 * Same as hash_four_mm(), but do the load and broadcast.
 */
static __m256i
hash_four(const uint8_t str[static 16], const uint8_t perm[static 32])
{
	__m256i src;

	src = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)str));

	return (hash_four_mm(src, perm));
}

/*
 * Compute hashes of the eight eight character strings starting at str.
 * 15 characters of str are accessed, but it must be 16 characters long
 * as we do a 16-byte load.
 */
static __m256i
hash_eight(const uint8_t str[static 16])
{
	__m256i lo, hi;

	lo = hash_four(str, shuflo);
	hi = hash_four(str, shufhi);

	/* compute the hash as lo * SIGMA**4 + hi */
	lo = _mm256_mullo_epi32(lo, _mm256_set1_epi32(SIGMA4));

	return (_mm256_add_epi32(lo, hi));
}

struct carry16 {
	__m256i eight0;	/* hash_eight(str + 0) */
	__m256i four8;	/* hash_four(str + 8) */
};

/*
 * Compute hashes of eight 16 character chunks and return them.
 * *lo is assumed to hold carry_sixteen(str) and is updated to hold
 * carry_sixteen(str + 16) when the function returns.  The computed
 * hashes are written to reslo and reshi.
 */
static void
hash_sixteen(__m256i *restrict sixteen0, __m256i *restrict sixteen8,
    const uint8_t str[48], struct carry16 *restrict carry)
{
	__m256i src;
	__m256i eight0, eight8, eight16;
	__m256i four8, four12, four16, four20, four24;

	src = _mm256_loadu_si256((__m256i *)(str + 16));

	four8 = carry->four8;
	four16 = hash_four_mm(_mm256_permute4x64_epi64(src, 0x44), shufs + 0*4); /* src[0,1,0,1] */
	four24 = hash_four_mm(_mm256_permute4x64_epi64(src, 0x99), shufs + 0*4); /* src[1,2,1,2] */
	four12 = _mm256_permute2x128_si256(four8, four16, 0x21);
	four20 = _mm256_permute2x128_si256(four16, four24, 0x21);

	eight0 = carry->eight0;
	eight8 = _mm256_add_epi32(_mm256_mullo_epi32(four8, _mm256_set1_epi32(SIGMA4)), four12);
	eight16 = _mm256_add_epi32(_mm256_mullo_epi32(four16, _mm256_set1_epi32(SIGMA4)), four20);

	*sixteen0 = _mm256_add_epi32(_mm256_mullo_epi32(eight0, _mm256_set1_epi32(SIGMA8)), eight8);
	*sixteen8 = _mm256_add_epi32(_mm256_mullo_epi32(eight8, _mm256_set1_epi32(SIGMA8)), eight16);

	carry->eight0 = eight16;
	carry->four8 = four24;
}

/*
 * Compute the initial carry for hash_sixteen and store it in carry.
 */
static void
carry_sixteen(struct carry16 *carry, const uint8_t str[32])
{
	__m256i src, four0, four4, four8, eight0;

	src = _mm256_loadu_si256((__m256i *)str);
	four0 = hash_four_mm(_mm256_permute4x64_epi64(src, 0x44), shufs + 0*4); /* src[0,1,0,1] */
	four8 = hash_four_mm(_mm256_permute4x64_epi64(src, 0x99), shufs + 0*4); /* src[1,2,1,2] */
	four4 = _mm256_permute2x128_si256(four0, four8, 0x21);
	eight0 = _mm256_add_epi32(_mm256_mullo_epi32(four0, _mm256_set1_epi32(SIGMA4)), four4);

	carry->eight0 = eight0;
	carry->four8 = four8;
}

/*
 * Hash 16 character chunks without carry (convenience function).
 */
static void
hash_sixteen_nc(__m256i *restrict sixteen0, __m256i *restrict sixteen8, const uint8_t str[32])
{
	struct carry16 c;

	carry_sixteen(&c, str);
	hash_sixteen(sixteen0, sixteen8, str, &c);
}

/*
 * Seed the hashes array with hashes of the first k sixteen-character prefixes.
 * Assumes k >= 8.  hashes must hold k entries.
 */
static void
seed_sixteen(uint32_t hashes[], const uint8_t str[], size_t k)
{
	struct carry16 carry;
	__m256i hashlo, hashhi;
	size_t i;

	carry_sixteen(&carry, str);
	for (i = 0; i + 16 < k; i += 16) {
		hash_sixteen(&hashlo, &hashhi, str + i, &carry);
		_mm256_storeu_si256((__m256i *)(hashes + i), hashlo);
		_mm256_storeu_si256((__m256i *)(hashes + i + 8), hashhi);
	}

	/* last 1..16 elements */
	hash_sixteen_nc(&hashlo, &hashhi, str + k - 16);
	_mm256_storeu_si256((__m256i *)(hashes + k - 16), hashlo);
	_mm256_storeu_si256((__m256i *)(hashes + k - 8), hashhi);
}

/*
 * Like first_chunk8(), but assume hashes() holds 16-character hashes.
 * Return 16 results in *reslo, *reshi.
 */
static void
first_chunk16(__m256i *reslo, __m256i *reshi, const uint8_t str[],
    const uint32_t hashes[], size_t k)
{
	size_t i;
	__m256i inlo, inhi, hashlo, hashhi;

	hashlo = _mm256_loadu_si256((const __m256i *)hashes);
	hashhi = _mm256_loadu_si256((const __m256i *)(hashes + 8));

	/* use hashes for first chunks of eight chars each */
	for (i = 16; i + 16 <= k; i += 16) {
		inlo = _mm256_loadu_si256((const __m256i *)(hashes + i));
		inhi = _mm256_loadu_si256((const __m256i *)(hashes + i + 8));
		hashlo = _mm256_mullo_epi32(hashlo, _mm256_set1_epi32(SIGMA16));
		hashhi = _mm256_mullo_epi32(hashhi, _mm256_set1_epi32(SIGMA16));
		hashlo = _mm256_add_epi32(hashlo, inlo);
		hashhi = _mm256_add_epi32(hashhi, inhi);
	}

	/* process remaining characters one by one */
	for (; i < k; i++) {
		inlo = _mm256_cvtepu8_epi32(_mm_loadu_si64(str + i));
		inhi = _mm256_cvtepu8_epi32(_mm_loadu_si64(str + i + 8));
		hashlo = _mm256_add_epi32(_mm256_slli_epi32(hashlo, SSHIFT), hashlo);
		hashhi = _mm256_add_epi32(_mm256_slli_epi32(hashhi, SSHIFT), hashhi);
		hashlo = _mm256_add_epi32(hashlo, inlo);
		hashhi = _mm256_add_epi32(hashhi, inhi);
	}

	*reslo = hashlo;
	*reshi = hashhi;
}

void
rabinkarp_avx2(uint32_t *hashes, const uint8_t *str, size_t n, size_t k)
{
	/* SIMD kernel cannot be used on short inputs */
	if (n <= k + 32) {
		rabinkarp_scalar(hashes, str, n, k);
		return;
	}

	switch (k) {
	case 0:	memset(hashes, 0, sizeof *hashes * (n + 1));
		break;

	case 1:	rabinkarp_1(hashes, str, n, k);
		break;

	case 2:	rabinkarp_2(hashes, str, n, k);
		break;

	case 3:	rabinkarp_34(hashes, str, n, k, shuf3);
		break;

	case 4:	rabinkarp_34(hashes, str, n, k, shuflo);
		break;
	case 5:
	case 6:
	case 7:
	case 8:	rabinkarp_5678(hashes, str, n, k);
		break;

	case 9:
	case 10:
	case 11:
	case 12:
		rabinkarp_9_12(hashes, str, n,k );
		break;

	case 13:
	case 14:
	case 15:
		rabinkarp_12_15(hashes, str, n, k);
		break;

	case 16:
		rabinkarp_16(hashes, str, n, k);
		break;

	case 17:
	case 18:
	case 19:
	case 20:
	case 21:
	case 22:
	case 23:
	case 24:
		rabinkarp_17_24(hashes, str, n, k);
		break;

	case 25:
	case 26:
	case 27:
	case 28:
	case 29:
	case 30:
	case 31:
		rabinkarp_25_32(hashes, str, n, k);
		break;

	default:
		rabinkarp_long(hashes, str, n, k);
	}
}

/*
 * Generate single-character hashes by just zero-extending the character to 32 bits.
 */
static void
rabinkarp_1(uint32_t *hashes, const uint8_t *str, size_t n, size_t k)
{
	size_t i;

	assert(k == 1);
	assert(n >= 8);

	for (i = 0; i + 8 < n; i += 8)
		_mm256_storeu_si256((__m256i *)(hashes + i), _mm256_cvtepu8_epi32(_mm_loadu_si64(str + i)));

	/* convert last 8 bytes */
	_mm256_storeu_si256((__m256i *)(hashes + n - 8), _mm256_cvtepu8_epi32(_mm_loadu_si64(str + n - 8)));
}

/*
 * Generate two-character hashes.
 */
static void
rabinkarp_2(uint32_t *hashes, const uint8_t *str, size_t n, size_t k)
{
	__m128i accum;
	size_t i;

	assert(k == 2);
	assert(n >= 9);

	for (i = 0; i + 9 < n; i += 8) {
		/* load sliding window of character pairs */
		accum = _mm_loadu_si128((const __m128i *)(str + i));
		accum = _mm_shuffle_epi8(accum, _mm_load_si128((const __m128i *)shuf2));

		/* reduce (a, b) to (a * SIGMA + b), zero-extend, and store */
		accum = _mm_maddubs_epi16(accum, _mm_load_si128((const __m128i *)sigma0));
		_mm256_storeu_si256((__m256i *)(hashes + i), _mm256_cvtepu16_epi32(accum));
	}

	/* hash last 8 pairs */

	/* load sliding window of character pairs */
	accum = _mm_loadu_si128((const __m128i *)(str + n - 9));
	accum = _mm_shuffle_epi8(accum, _mm_load_si128((const __m128i *)shuf2));

	/* reduce (a, b) to (a * SIGMA + b), zero-extend, and store */
	accum = _mm_maddubs_epi16(accum, _mm_load_si128((const __m128i *)sigma0));
	_mm256_storeu_si256((__m256i *)(hashes + n - 9), _mm256_cvtepu16_epi32(accum));
}

/*
 * Generate three or four-character hashes depending on perm.
 */
static void
rabinkarp_34(uint32_t *hashes, const uint8_t *str, size_t n, size_t k, const uint8_t perm[static 32])
{
	__m256i hash;
	size_t i;

	assert(k <= 4);
	assert(n >= k + 7);

	for (i = 0; i + k + 7 < n; i += 8) {
		hash = hash_four(str + i, perm);
		_mm256_storeu_si256((__m256i *)(hashes + i), hash);
	}

	/* hash last 8 tuples */
	hash = hash_four(str + n - k - 7, perm);
	_mm256_storeu_si256((__m256i *)(hashes + n - k - 7), hash);
}

/*
 * Generate four to eight-character hashes.
 */
static void
rabinkarp_5678(uint32_t *hashes, const uint8_t *str, size_t n, size_t k)
{
	__m256i lo, hi;
	size_t i;

	assert(k >= 5);
	assert(k <= 8);
	assert(n >= k + 7);

	for (i = 0; i + k + 7 < n; i += 8) {
		lo = hash_four(str + i, shuflos[k - 5]);
		hi = hash_four(str + i, shufs + 4 * (k - 4));

		/* compute the hash as lo * SIGMA**4 + hi */
		lo = _mm256_mullo_epi32(lo, _mm256_set1_epi32(SIGMA4));
		_mm256_storeu_si256((__m256i *)(hashes + i), _mm256_add_epi32(lo, hi));
	}

	/* last 1..8 elements */
	lo = hash_four(str + n - k - 7, shuflos[k - 5]);
	hi = hash_four(str + n - k - 7, shufs + 4 * (k - 4));

	/* compute the hash as lo * SIGMA**4 + hi */
	lo = _mm256_mullo_epi32(lo, _mm256_set1_epi32(SIGMA4));
	_mm256_storeu_si256((__m256i *)(hashes + n - k - 7), _mm256_add_epi32(lo, hi));
}

/*
 * Hash strings of 9--12 characters.
 */
static void
rabinkarp_9_12(uint32_t *hashes, const uint8_t *str, size_t n, size_t k)
{
	__m256i lo, hash;
	size_t i;

	assert(k >= 9);
	assert(k <= 12);
	assert(n >= k + 7);

	for (i = 0; i + k + 7 < n; i += 8) {
		lo = hash_four(str + i, shuflos[k - 9]);

		/* compute the hash as lo * SIGMA**8 + hash_eight(...) */
		lo = _mm256_mullo_epi32(lo, _mm256_set1_epi32(SIGMA8));
		hash = _mm256_add_epi32(lo, hash_eight(str + i + k - 8));
		_mm256_storeu_si256((__m256i *)(hashes + i), hash);
	}

	/* last 1--8 elements */
	lo = hash_four(str + n - k - 7, shuflos[k - 9]);

	/* compute the hash as lo * SIGMA**8 + hash_eight(...) */
	lo = _mm256_mullo_epi32(lo, _mm256_set1_epi32(SIGMA8));
	hash = _mm256_add_epi32(lo, hash_eight(str + n - 15));
	_mm256_storeu_si256((__m256i *)(hashes + n - k - 7), hash);
}

/*
 * Hash strings of 12--15 characters.
 *
 * This is done by hashing 16 characters and then subtracting the hash of
 * 1--4 characters from it.
 */
static void
rabinkarp_12_15(uint32_t *hashes, const uint8_t *str, size_t n, size_t k)
{
	struct carry16 carry;
	__m256i hashlo, hashhi, headlo, headhi, vheadsigma;
	size_t i;
	uint32_t headsigma = SIGMA8 * SIGMA4;

	assert(k >= 12);
	assert(k < 16);
	assert(n >= k + 15);

	for (i = 12; i < k; i++)
		headsigma *= SIGMA;

	vheadsigma = _mm256_set1_epi32(headsigma);

	/*
	 * To avoid reading ahead of the string, process the first
	 * 8 hashes manually.
	 */
	headlo = _mm256_mullo_epi32(hash_four(str, shuflo), _mm256_set1_epi32(SIGMA8));
	hashlo = hash_eight(str + 4);
	hashlo = _mm256_add_epi32(hashlo, headlo);

	for (i = 12; i < k; i++) {
		headlo = _mm256_cvtepu8_epi32(_mm_loadu_si64(str + i));
		hashlo = _mm256_add_epi32(_mm256_slli_epi32(hashlo, SSHIFT), hashlo);
		hashlo = _mm256_add_epi32(hashlo, headlo);
	}

	_mm256_storeu_si256((__m256i *)hashes, hashlo);

	carry_sixteen(&carry, str + 8 + k - 16);
	for (i = 8; i + k + 15 < n; i += 16) {
		headlo = _mm256_mullo_epi32(hash_four(str + i + k - 16, shuflos[15 - k]), vheadsigma);
		headhi = _mm256_mullo_epi32(hash_four(str + i + k - 8, shuflos[15 - k]), vheadsigma);
		hash_sixteen(&hashlo, &hashhi, str + i + k - 16, &carry);
		hashlo = _mm256_sub_epi32(hashlo, headlo);
		hashhi = _mm256_sub_epi32(hashhi, headhi);
		_mm256_storeu_si256((__m256i *)(hashes + i), hashlo);
		_mm256_storeu_si256((__m256i *)(hashes + i + 8), hashhi);
	}

	/* last 1--16 elements */
	headlo = _mm256_mullo_epi32(hash_four(str + n - 31, shuflos[15 - k]), vheadsigma);
	headhi = _mm256_mullo_epi32(hash_four(str + n - 23, shuflos[15 - k]), vheadsigma);
	hash_sixteen_nc(&hashlo, &hashhi, str + n - 31);
	hashlo = _mm256_sub_epi32(hashlo, headlo);
	hashhi = _mm256_sub_epi32(hashhi, headhi);
	_mm256_storeu_si256((__m256i *)(hashes + n - k - 15), hashlo);
	_mm256_storeu_si256((__m256i *)(hashes + n - k - 7), hashhi);
}

/*
 * Hash strings of exactly 16 characters.
 */
static void
rabinkarp_16(uint32_t *hashes, const uint8_t *str, size_t n, size_t k)
{
	struct carry16 carry;
	__m256i hashlo, hashhi;
	size_t i;

	assert(k == 16);
	assert(n >= k + 15);

	carry_sixteen(&carry, str);
	for (i = 0; i + k + 15 < n; i += 16) {
		hash_sixteen(&hashlo, &hashhi, str + i, &carry);
		_mm256_storeu_si256((__m256i *)(hashes + i), hashlo);
		_mm256_storeu_si256((__m256i *)(hashes + i + 8), hashhi);
	}

	/* last 1--16 elements */
	hash_sixteen_nc(&hashlo, &hashhi, str + n - k - 15);
	_mm256_storeu_si256((__m256i *)(hashes + n - k - 15), hashlo);
	_mm256_storeu_si256((__m256i *)(hashes + n - k - 7), hashhi);
}

/*
 * Hash strings of 17 to 24 characters.
 *
 * Use a proper Rabin-Karp algorithm, keeping the hashes to be removed in
 * a ring buffer in registers.
 */
static void
rabinkarp_17_24(uint32_t *hashes, const uint8_t *str, size_t n, size_t k)
{
	struct carry16 carry;
	__m256i hashlo, hashhi, oldlo, oldhi, newlo, newhi;
	__m256i ring0, ring1, ring2, viota, mask, perm;
	__m256i headlo, headhi;
	size_t i;
	uint32_t antisigma, seed[24];

	assert(k > 16);
	assert(k <= 24);
	assert(n > k + 32);

	antisigma = -uint32pow(SIGMA, k);

	/* compute masks and permutations */
	viota = _mm256_cvtepi8_epi32(_mm_loadu_si64(iota));
	perm = _mm256_add_epi32(viota, _mm256_set1_epi32(24 - k));
	mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(24 - k), viota);

	/* populate ring buffer */
	memset(seed, 0, 8 * sizeof *seed);
	seed_sixteen(seed + 24 - k, str, k);
	ring0 = _mm256_loadu_si256((__m256i *)(seed + 0));
	ring1 = _mm256_loadu_si256((__m256i *)(seed + 8));
	ring2 = _mm256_loadu_si256((__m256i *)(seed + 16));

	/* compute initial hashes */
	first_chunk16(&hashlo, &hashhi, str, seed + 24 - k, k);
	carry_sixteen(&carry, str + k);
	_mm256_storeu_si256((__m256i *)(hashes + 0), hashlo);
	_mm256_storeu_si256((__m256i *)(hashes + 8), hashhi);

	for (i = 0; i + k + 31 < n; i += 16) {
		/* slices hashes to be removed out of the ring buffer */
		oldlo = _mm256_permutevar8x32_epi32(_mm256_blendv_epi8(ring0, ring1, mask), perm);
		oldhi = _mm256_permutevar8x32_epi32(_mm256_blendv_epi8(ring1, ring2, mask), perm);
		hash_sixteen(&newlo, &newhi, str + i + k, &carry);
		
		/* shift new into the ring buffer */
		ring0 = ring2;
		ring1 = newlo;
		ring2 = newhi;

		/* compute new hash as hash * SIGMA**16 + new + antisigma * old */
		hashlo = _mm256_mullo_epi32(hashlo, _mm256_set1_epi32(SIGMA16));
		hashhi = _mm256_mullo_epi32(hashhi, _mm256_set1_epi32(SIGMA16));
		oldlo = _mm256_mullo_epi32(oldlo, _mm256_set1_epi32(antisigma));
		oldhi = _mm256_mullo_epi32(oldhi, _mm256_set1_epi32(antisigma));
		hashlo = _mm256_add_epi32(_mm256_add_epi32(oldlo, newlo), hashlo);
		hashhi = _mm256_add_epi32(_mm256_add_epi32(oldhi, newhi), hashhi);
		_mm256_storeu_si256((__m256i *)(hashes + i + 16), hashlo);
		_mm256_storeu_si256((__m256i *)(hashes + i + 24), hashhi);
	}

	/* compute the final 1--16 hashes directly */

	/* hash first 1--3 characters of each hash */
	headlo = hash_four(str + n - k - 15, shuflos[(k - 1) & 3]);
	headhi = hash_four(str + n - k - 7, shuflos[(k - 1) & 3]);

	if (k > 20) {
		/* hash next 4 characters of each hash */
		newlo = hash_four(str + n - 35, shuflo);
		newhi = hash_four(str + n - 27, shuflo);

		/* join the two */
		headlo = _mm256_add_epi32(_mm256_mullo_epi32(headlo, _mm256_set1_epi32(SIGMA4)), newlo);
		headhi = _mm256_add_epi32(_mm256_mullo_epi32(headhi, _mm256_set1_epi32(SIGMA4)), newhi);
	}

	/* hash last 16 characters of each hash */
	hash_sixteen_nc(&newlo, &newhi, str + n - 31);
	hashlo = _mm256_add_epi32(_mm256_mullo_epi32(headlo, _mm256_set1_epi32(SIGMA16)), newlo);
	hashhi = _mm256_add_epi32(_mm256_mullo_epi32(headhi, _mm256_set1_epi32(SIGMA16)), newhi);
	_mm256_storeu_si256((__m256i *)(hashes + n - k - 15), hashlo);
	_mm256_storeu_si256((__m256i *)(hashes + n - k - 7), hashhi);
}


/*
 * Hash strings of 25 to 32 characters.
 *
 * Like rabinkarp_17_24, but the ring buffer is one longer.
 */
static void
rabinkarp_25_32(uint32_t *hashes, const uint8_t *str, size_t n, size_t k)
{
	struct carry16 carry;
	__m256i hashlo, hashhi, oldlo, oldhi, newlo, newhi;
	__m256i ring0, ring1, ring2, ring3, viota, mask, perm;
	size_t i;
	uint32_t antisigma, seed[32];

	assert(k > 24);
	assert(k <= 32);
	assert(n > k + 32);

	antisigma = -uint32pow(SIGMA, k);

	/* compute masks and permutations */
	viota = _mm256_cvtepi8_epi32(_mm_loadu_si64(iota));
	perm = _mm256_add_epi32(viota, _mm256_set1_epi32(32 - k));
	mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(32 - k), viota);

	/* populate ring buffer */
	memset(seed, 0, 8 * sizeof *seed);
	seed_sixteen(seed + 32 - k, str, k);
	ring0 = _mm256_loadu_si256((__m256i *)(seed + 0));
	ring1 = _mm256_loadu_si256((__m256i *)(seed + 8));
	ring2 = _mm256_loadu_si256((__m256i *)(seed + 16));
	ring3 = _mm256_loadu_si256((__m256i *)(seed + 24));

	/* compute initial hashes */
	first_chunk16(&hashlo, &hashhi, str, seed + 32 - k, k);
	carry_sixteen(&carry, str + k);
	_mm256_storeu_si256((__m256i *)(hashes + 0), hashlo);
	_mm256_storeu_si256((__m256i *)(hashes + 8), hashhi);

	for (i = 0; i + k + 31 < n; i += 16) {
		/* slices hashes to be removed out of the ring buffer */
		oldlo = _mm256_permutevar8x32_epi32(_mm256_blendv_epi8(ring0, ring1, mask), perm);
		oldhi = _mm256_permutevar8x32_epi32(_mm256_blendv_epi8(ring1, ring2, mask), perm);
		hash_sixteen(&newlo, &newhi, str + i + k, &carry);
		
		/* shift new into the ring buffer */
		ring0 = ring2;
		ring1 = ring3;
		ring2 = newlo;
		ring3 = newhi;

		/* compute new hash as hash * SIGMA**16 + new + antisigma * old */
		hashlo = _mm256_mullo_epi32(hashlo, _mm256_set1_epi32(SIGMA16));
		hashhi = _mm256_mullo_epi32(hashhi, _mm256_set1_epi32(SIGMA16));
		oldlo = _mm256_mullo_epi32(oldlo, _mm256_set1_epi32(antisigma));
		oldhi = _mm256_mullo_epi32(oldhi, _mm256_set1_epi32(antisigma));
		hashlo = _mm256_add_epi32(_mm256_add_epi32(oldlo, newlo), hashlo);
		hashhi = _mm256_add_epi32(_mm256_add_epi32(oldhi, newhi), hashhi);
		_mm256_storeu_si256((__m256i *)(hashes + i + 16), hashlo);
		_mm256_storeu_si256((__m256i *)(hashes + i + 24), hashhi);
	}

	/*
	 * process the final 1..16 entries by reloading with the proper
	 * (mis)alignment and then doing one final iteration.
	 */
	hashlo = _mm256_loadu_si256((__m256i *)(hashes + n - k - 31));
	hashhi = _mm256_loadu_si256((__m256i *)(hashes + n - k - 23));
	hash_sixteen_nc(&oldlo, &oldhi, str + n - k - 31);
	hash_sixteen_nc(&newlo, &newhi, str + n - 31);

	/* compute new hash as hash * SIGMA**16 + new + antisigma * old */
	hashlo = _mm256_mullo_epi32(hashlo, _mm256_set1_epi32(SIGMA16));
	hashhi = _mm256_mullo_epi32(hashhi, _mm256_set1_epi32(SIGMA16));
	oldlo = _mm256_mullo_epi32(oldlo, _mm256_set1_epi32(antisigma));
	oldhi = _mm256_mullo_epi32(oldhi, _mm256_set1_epi32(antisigma));
	hashlo = _mm256_add_epi32(_mm256_add_epi32(oldlo, newlo), hashlo);
	hashhi = _mm256_add_epi32(_mm256_add_epi32(oldhi, newhi), hashhi);
	_mm256_storeu_si256((__m256i *)(hashes + n - k - 15), hashlo);
	_mm256_storeu_si256((__m256i *)(hashes + n - k - 7), hashhi);
}

/*
 * Hash long strings using the hashes array to cache eight-character hashes
 * to be removed from the hash.
 */
static void
rabinkarp_long(uint32_t *hashes, const uint8_t *str, size_t n, size_t k)
{
	struct carry16 carry;
	__m256i hashlo, hashhi, oldlo, oldhi, newlo, newhi;
	size_t i;
	uint32_t antisigma;

	assert(n > k + 32);
	assert(k >= 8);

	antisigma = -uint32pow(SIGMA, k);

	/* seed the hash array with hashes of length 16 snippets */
	seed_sixteen(hashes, str, k);

	first_chunk16(&hashlo, &hashhi, str, hashes, k);

	carry_sixteen(&carry, str + k);
	for (i = 0; i + k + 31 < n; i += 16) {
		/* load hashes to be added/removed */
		oldlo = _mm256_loadu_si256((__m256i *)(hashes + i));
		oldhi = _mm256_loadu_si256((__m256i *)(hashes + i + 8));
		hash_sixteen(&newlo, &newhi, str + i + k, &carry);

		/* replace old with the previous iteration's hash and stash new */
		_mm256_storeu_si256((__m256i *)(hashes + i), hashlo);
		_mm256_storeu_si256((__m256i *)(hashes + i + 8), hashhi);
		_mm256_storeu_si256((__m256i *)(hashes + i + k), newlo);
		_mm256_storeu_si256((__m256i *)(hashes + i + k + 8), newhi);

		/* compute new hash as hash * SIGMA**16 + new + antisigma * old */
		hashlo = _mm256_mullo_epi32(hashlo, _mm256_set1_epi32(SIGMA16));
		hashhi = _mm256_mullo_epi32(hashhi, _mm256_set1_epi32(SIGMA16));
		oldlo = _mm256_mullo_epi32(oldlo, _mm256_set1_epi32(antisigma));
		oldhi = _mm256_mullo_epi32(oldhi, _mm256_set1_epi32(antisigma));
		hashlo = _mm256_add_epi32(_mm256_add_epi32(oldlo, newlo), hashlo);
		hashhi = _mm256_add_epi32(_mm256_add_epi32(oldhi, newhi), hashhi);
	}

	/* store final main loop hash */
	_mm256_storeu_si256((__m256i *)(hashes + i), hashlo);
	_mm256_storeu_si256((__m256i *)(hashes + i + 8), hashhi);

	/*
	 * process the final 1..16 entries by reloading with the proper
	 * (mis)alignment and then doing one final iteration.
	 */
	hashlo = _mm256_loadu_si256((__m256i *)(hashes + n - k - 31));
	hashhi = _mm256_loadu_si256((__m256i *)(hashes + n - k - 23));
	hash_sixteen_nc(&oldlo, &oldhi, str + n - k - 31);
	hash_sixteen_nc(&newlo, &newhi, str + n - 31);

	/* compute new hash as hash * SIGMA**16 + new + antisigma * old */
	hashlo = _mm256_mullo_epi32(hashlo, _mm256_set1_epi32(SIGMA16));
	hashhi = _mm256_mullo_epi32(hashhi, _mm256_set1_epi32(SIGMA16));
	oldlo = _mm256_mullo_epi32(oldlo, _mm256_set1_epi32(antisigma));
	oldhi = _mm256_mullo_epi32(oldhi, _mm256_set1_epi32(antisigma));
	hashlo = _mm256_add_epi32(_mm256_add_epi32(oldlo, newlo), hashlo);
	hashhi = _mm256_add_epi32(_mm256_add_epi32(oldhi, newhi), hashhi);
	_mm256_storeu_si256((__m256i *)(hashes + n - k - 15), hashlo);
	_mm256_storeu_si256((__m256i *)(hashes + n - k - 7), hashhi);
}

#endif /* __amd64__ || __i386__ */
