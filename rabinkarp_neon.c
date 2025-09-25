#if __arm__ || __aarch64__

#include <arm_neon.h>
#include <assert.h>
#include <stdalign.h>
#include <string.h>

#include "rabinkarp.h"
#include "intpow.h"

#define SIGMA4 (SIGMA * SIGMA * SIGMA * SIGMA)
#define SIGMA8 (SIGMA4 * SIGMA4)

static rabinkarp_func rabinkarp_1, rabinkarp_2, rabinkarp_34, rabinkarp_5678;
static rabinkarp_func rabinkarp_8, rabinkarp_9_12, rabinkarp_long;

/* get bytes 1..8 of input into a vector of halfwords */
static const alignas(16) uint8_t shuf2[16] = {
	1, -1, 2, -1, 3, -1, 4, -1, 5, -1, 6, -1, 7, -1, 8, -1,
};

static const alignas(16) uint8_t iota[16] = {
	0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
};

/*
 * Permute the first 6 bytes of input such that hash_four() computes
 * hashes of length 1, 2, 3, or 4 prefixes.
 */
#define shuf3 shuflos[2]
#define shuflo shuflos[3]
static const alignas(16) uint8_t shuflos[4][16] = {
	{ -1, -1, -1, -1, -1, -1, -1, -1,  -1, -1, -1, -1,  0, 1, 2, 3, },
	{ -1, -1, -1, -1,  0,  1,  2,  3,  -1, -1, -1, -1,  1, 2, 3, 4, },
	{ -1, -1, -1, -1,  1,  2,  3,  4,   0,  1,  2,  3,  2, 3, 4, 5, },
	{  0,  1,  2,  3,  2,  3,  4,  5,   1,  2,  3,  4,  3, 4, 5, 6, }
};

static uint32x4_t
hash_four(const uint8_t str[static 16], uint8x16_t perm)
{
	uint8x16_t hash1;
	uint16x8_t hash2;
	uint32x4_t hash4;
	uint8x8_t sigma1;
	uint16x4_t sigma2;

	sigma1 = vdup_n_u8(SIGMA);
	sigma2 = vdup_n_u16(SIGMA * SIGMA);

	hash1 = vqtbl1q_u8(vld1q_u8(str), perm);
	hash2 = vmlal_u8(vmovl_high_u8(hash1), vget_low_u8(hash1), sigma1);
	hash4 = vmlal_u16(vmovl_high_u16(hash2), vget_low_u16(hash2), sigma2);

	return (hash4);
}

/*
 * Compute eight eight-character hashes of str and store them in hashes.
 * lo is assumed to hold hash_four(str, shuflo); hash_four(str + 8, shuflo)
 * is returned to compute lo for the hashes of the next iteration.
 */
static uint32x4_t
hash_eight(uint32_t hashes[static 8], const uint8_t str[static 16], uint32x4_t lo)
{
	uint8x16_t loperm, midperm, hiperm;
	uint32x4_t mid, hi;

	loperm = vld1q_u8(shuflo);
	midperm = vaddq_u8(loperm, vdupq_n_u8(4));
	hiperm = vaddq_u8(loperm, vdupq_n_u8(8));

	/*
	 * lo:  (0  1  2  3) ( 1  2  3  4) ( 2  3  4  5) ( 3  4  5  6)
	 * mid: (4  5  6  7) ( 5  6  7  8) ( 6  7  8  9) ( 7  8  9 10)
	 * hi:  (8  9 10 11) ( 9 10 11 12) (10 11 12 13) (11 12 13 14)
	 */
	mid = hash_four(str, midperm);
	hi = hash_four(str, hiperm);
	vst1q_u32(hashes, vmlaq_u32(mid, lo, vdupq_n_u32(SIGMA4)));
	vst1q_u32(hashes + 4, vmlaq_u32(hi, mid, vdupq_n_u32(SIGMA4)));

	return (hi);
}

/*
 * Compute the hashes of the first 8 length k substrings of str.
 * Use 8-character hashes in hashes to do it quicker.  Assumes k >= 8.
 */
static void
first_chunk(uint32x4_t *restrict hashlo, uint32x4_t *restrict hashhi,
    const uint8_t str[], const uint32_t hashes[], size_t k)
{
	uint32x4_t lo, hi;
	size_t i;

	lo = vld1q_u32(hashes);
	hi = vld1q_u32(hashes + 4);

	/* use hashes for first chunks of eight chars each */
	for (i = 8; i + 8 <= k; i += 8) {
		lo = vmlaq_u32(vld1q_u32(hashes + i), lo, vdupq_n_u32(SIGMA8));
		hi = vmlaq_u32(vld1q_u32(hashes + i + 4), hi, vdupq_n_u32(SIGMA8));
	}

	/* process remaining characters one by one */
	for (; i < k; i++) {
		uint16x8_t in;
		uint32x4_t inlo, inhi;

		in = vmovl_u8(vld1_u8(str + i));
		inlo = vmovl_u16(vget_low_u16(in));
		inhi = vmovl_high_u16(in);
		lo = vmlaq_u32(inlo, lo, vdupq_n_u32(SIGMA));
		hi = vmlaq_u32(inhi, hi, vdupq_n_u32(SIGMA));
	}

	*hashlo = lo;
	*hashhi = hi;
}

/*
 * Seed the hashes array with hashes of the first k eight-character prefixes.
 * Assumes k >= 8.  hashes must hold k entries.
 */
static void
seed_eight(uint32_t hashes[], const uint8_t str[], size_t k)
{
	uint32x4_t lo;
	size_t i;

	lo = hash_four(str, vld1q_u8(shuflo));
	for (i = 0; i + 8 < k; i+= 8)
		lo = hash_eight(hashes + i, str + i, lo);

	/* last 1..8 elements */
	hash_eight(hashes + k - 8, str + k - 8, hash_four(str + k - 8, vld1q_u8(shuflo)));
}

void
rabinkarp_neon(uint32_t hashes[], const uint8_t str[], size_t n, size_t k)
{
	if (n <= k + 16)
		rabinkarp_scalar(hashes, str, n, k);

	switch (k) {
	case 0:	memset(hashes, 0, sizeof *hashes * (n + 1));
		break;

	case 1:	rabinkarp_1(hashes, str, n, k);
		break;

	case 2:	rabinkarp_2(hashes, str, n, k);
		break;

	case 3:
	case 4:	rabinkarp_34(hashes, str, n, k);
		break;

	case 5:
	case 6:
	case 7:	rabinkarp_5678(hashes, str, n, k);
		break;

	case 8:	rabinkarp_8(hashes, str, n, k);
		break;

	case 9:
	case 10:
	case 11:
	case 12:
		rabinkarp_9_12(hashes, str, n, k);
		break;

	default:
		rabinkarp_long(hashes, str, n, k);
	}
}

static void
rabinkarp_1(uint32_t hashes[], const uint8_t str[], size_t n, size_t k)
{
	assert (k == 1);
	assert (n >= 8);

	uint8x16x4_t st;
	size_t i;

	st.val[1] = vdupq_n_u8(0);
	st.val[2] = vdupq_n_u8(0);
	st.val[3] = vdupq_n_u8(0);

	for (i = 0; i + 8 < n; i += 8) {
		/* zero extend string to 32 bits */
		st.val[0] = vld1q_u8(str + i);
		vst4q_u8((void *)(hashes + i), st);
	}

	/* zero extend final 8 characters */
	/* zero extend string to 32 bits */
	st.val[0] = vld1q_u8(str + n - 8);
	vst4q_u8((void *)(hashes + n - 8), st);
}

static void
rabinkarp_2(uint32_t hashes[], const uint8_t str[], size_t n, size_t k)
{
	uint16x8x2_t st;
	uint8x16_t vstr;
	uint16x8_t hash, hi;
	uint8x8_t sigma1;
	size_t i;

	assert(k == 2);
	assert(n >= 9);

	st.val[1] = vdupq_n_u16(0);
	sigma1 = vdup_n_u8(SIGMA);

	for (i = 0; i + 9 < n; i += 8) {
		vstr = vld1q_u8(str + i);
		hi = vreinterpretq_u16_u8(vqtbl1q_u8(vstr, vld1q_u8(shuf2)));
		hash = vmlal_u8(hi, vget_low_u8(vstr), sigma1);

		/* zero extend to 4 bytes and store */
		st.val[0] = hash;
		vst2q_u16((void *)(hashes + i), st);
	}

	/* hash last 8 tuples */
	vstr = vld1q_u8(str + n - 9);
	hi = vreinterpretq_u16_u8(vqtbl1q_u8(vstr, vld1q_u8(shuf2)));
	hash = vmlal_u8(hi, vget_low_u8(vstr), sigma1);

	/* zero extend to 4 bytes and store */
	st.val[0] = hash;
	vst2q_u16((void *)(hashes + n - 9), st);
}

static void
rabinkarp_34(uint32_t hashes[], const uint8_t str[], size_t n, size_t k)
{
	uint32x4_t hash;
	size_t i;
	const uint8_t *shuf;

	assert(k >= 3);
	assert(k <= 4);
	assert(n >= k + 3);

	shuf = k == 3 ? shuf3 : shuflo;

	for (i = 0; i + k + 3 < n; i += 4) {
		hash = hash_four(str + i, vld1q_u8(shuf));
		vst1q_u32(hashes + i, hash);
	}

	/* hash last 4 tuples */
	hash = hash_four(str + n - k - 3, vld1q_u8(shuf));
	vst1q_u32(hashes + n - k - 3, hash);
}

static void
rabinkarp_5678(uint32_t hashes[], const uint8_t str[], size_t n, size_t k)
{
	uint32x4_t lo, hi;
	uint8x16_t loperm, hiperm;
	size_t i;

	assert(k >= 5);
	assert(k <= 8);
	assert(n >= k + 3);

	loperm = vld1q_u8(shuflos[k - 5]);
	hiperm = vaddq_u8(vld1q_u8(shuflo), vdupq_n_u8(k - 4));
	
	for (i = 0; i + k + 3 < n; i += 4) {
		lo = hash_four(str + i, loperm);
		hi = hash_four(str + i, hiperm);
		vst1q_u32(hashes + i, vmlaq_u32(hi, lo, vdupq_n_u32(SIGMA4)));
	}

	/* hash last 4 tuples */
	lo = hash_four(str + n - k - 3, loperm);
	hi = hash_four(str + n - k - 3, hiperm);
	vst1q_u32(hashes + n - k - 3, vmlaq_u32(hi, lo, vdupq_n_u32(SIGMA4)));
}

static void
rabinkarp_8(uint32_t hashes[], const uint8_t str[], size_t n, size_t k)
{
	uint32x4_t lo;
	uint8x16_t loperm;
	size_t i;

	assert(k == 8);
	assert(n >= 16);

	loperm = vld1q_u8(shuflo);

	lo = hash_four(str, loperm);
	for (i = 0; i + k + 7 < n; i += 8)
		lo = hash_eight(hashes + i, str + i, lo);

	/* hash last 8 tuples */
	hash_eight(hashes + n - k - 7, str + n - k - 7, hash_four(str + n - k - 7, loperm));
}

static void
rabinkarp_9_12(uint32_t hashes[], const uint8_t str[], size_t n, size_t k)
{
	uint8x16_t loperm, headloperm, headhiperm;
	uint32x4_t lo, taillo, tailhi;
	uint32_t tail[8];
	size_t i;

	loperm = vld1q_u8(shuflo);
	headloperm = vld1q_u8(shuflos[k - 9]);
	headhiperm = vaddq_u8(headloperm, vdupq_n_u8(4));

	lo = hash_four(str + k - 8, loperm);
	for (i = 0; i + k + 7 < n; i += 8) {
		lo = hash_eight(tail, str + i + k - 8, lo);
		taillo = vld1q_u32(tail + 0);
		tailhi = vld1q_u32(tail + 4);
		taillo = vmlaq_u32(taillo, hash_four(str + i, headloperm), vdupq_n_u32(SIGMA8));
		tailhi = vmlaq_u32(tailhi, hash_four(str + i, headhiperm), vdupq_n_u32(SIGMA8));
		vst1q_u32(hashes + i, taillo);
		vst1q_u32(hashes + i + 4, tailhi);
	}

	/* hash last 8 tuples */
	lo = hash_eight(tail, str + n - 15, hash_four(str + n - 15, loperm));
	taillo = vld1q_u32(tail + 0);
	tailhi = vld1q_u32(tail + 4);
	taillo = vmlaq_u32(taillo, hash_four(str + n - k - 7, headloperm), vdupq_n_u32(SIGMA8));
	tailhi = vmlaq_u32(tailhi, hash_four(str + n - k - 7, headhiperm), vdupq_n_u32(SIGMA8));
	vst1q_u32(hashes + n - k - 7, taillo);
	vst1q_u32(hashes + n - k - 7, tailhi);
}

/*
 * Hash long strings using the hashes array to cache eight-character hashes
 * to be removed from the hash.
 *
 * See rabinkarp_avx2() for comments on the algorithm.
 */
static void
rabinkarp_long(uint32_t hashes[], const uint8_t str[], size_t n, size_t k)
{
	uint32x4_t lo, hashlo, hashhi, oldlo, oldhi;
	size_t i;
	uint32_t antisigma, old[8], new[8];

	assert(n > k + 16);
	assert(k >= 8);

	antisigma = -uint32pow(SIGMA, k);

	seed_eight(hashes, str, k);
	first_chunk(&hashlo, &hashhi, str, hashes, k);

	lo = hash_four(str + k, vld1q_u8(shuflo));
	for (i = 0; i + k + 15 < n; i += 8) {
		oldlo = vld1q_u32(hashes + i);
		oldhi = vld1q_u32(hashes + i + 4);
		lo = hash_eight(new, str + i + k, lo);

		vst1q_u32(hashes + i, hashlo);
		vst1q_u32(hashes + i + 4, hashhi);
		memcpy(hashes + i + k, new, sizeof new);

		oldlo = vmlaq_u32(vld1q_u32(new), oldlo, vdupq_n_u32(antisigma));
		oldhi = vmlaq_u32(vld1q_u32(new + 4), oldhi, vdupq_n_u32(antisigma));
		hashlo = vmlaq_u32(oldlo, hashlo, vdupq_n_u32(SIGMA8));
		hashhi = vmlaq_u32(oldhi, hashhi, vdupq_n_u32(SIGMA8));
	}

	vst1q_u32(hashes + i, hashlo);
	vst1q_u32(hashes + i + 4, hashhi);

	hashlo = vld1q_u32(hashes + n - k - 15);
	hashhi = vld1q_u32(hashes + n - k - 11);
	hash_eight(old, str + n - k - 15, hash_four(str + n - k - 15, vld1q_u8(shuflo)));
	hash_eight(new, str + n - 15, hash_four(str + n - 15, vld1q_u8(shuflo)));
	oldlo = vld1q_u32(old);
	oldhi = vld1q_u32(old + 4);

	oldlo = vmlaq_u32(vld1q_u32(new), oldlo, vdupq_n_u32(antisigma));
	oldhi = vmlaq_u32(vld1q_u32(new + 4), oldhi, vdupq_n_u32(antisigma));
	hashlo = vmlaq_u32(oldlo, hashlo, vdupq_n_u32(SIGMA8));
	hashhi = vmlaq_u32(oldhi, hashhi, vdupq_n_u32(SIGMA8));
	vst1q_u32(hashes + n - k - 7, hashlo);
	vst1q_u32(hashes + n - k - 3, hashhi);
}

#endif /* __arm__ || __aarch64__ */
