#include "rabinkarp.h"

#if __amd64__ || __i386__
static rabinkarp_func *rabinkarp_resolver(void) __attribute__((used));
rabinkarp_func rabinkarp __attribute__((ifunc("rabinkarp_resolver")));
static rabinkarp_func *
rabinkarp_resolver(void)
{
	unsigned eax = 7, ebx, ecx = 0;

	/* leaf EAX=7, ECX=0: extended features */
	asm("cpuid" : "=b"(ebx), "+a"(eax), "+c"(ecx) :: "edx");
	if (ebx & 0x20) /* AVX2 supported? */
		return (rabinkarp_avx2);
	else
		return (rabinkarp_scalar);
}
#elif __aarch64__
void
rabinkarp(uint32_t *hashes, const uint8_t *str, size_t n, size_t k)
{
	rabinkarp_neon(hashes, str, n, k);
}
#else /* !__amd64__ && !__i386__ */
void
rabinkarp(uint32_t *hashes, const uint8_t *str, size_t n, size_t k)
{
	rabinkarp_scalar(hashes, str, n, k);
}
#endif
