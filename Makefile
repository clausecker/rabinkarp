RM=		rm -f
CFLAGS+=	-Wall -g -O2 $(CFLAGS.$<)

# get -mavx2 only on platforms that support it
ARCH!=		uname -m
MAVX.amd64=	-mavx2
MAVX.x86_64=	-mavx2
MAVX.i386=	-mavx2
MAVX.i486=	-mavx2
MAVX.i586=	-mavx2
MAVX.i686=	-mavx2
CFLAGS.rabinkarp_avx2.c=	$(MAVX.$(ARCH))
MNEON.arm=	-march=armv7-a
MNEON.armv7=	-march=armv7-a
CFLAGS.rabinkarp_neon.c=	$(MNEON.$(ARCH))

BINARIES=	benchmark test
IMPLS=		rabinkarp_avx2.o \
		rabinkarp_dispatch.o \
		rabinkarp_funcs.o \
		rabinkarp_naive.o \
		rabinkarp_neon.o \
		rabinkarp_scalar.o \
		singlehash.o

all: librabinkarp.a $(BINARIES)

librabinkarp.a: $(IMPLS)
	$(AR) rcs $@ $?

benchmark: benchmark.o benchframework.o librabinkarp.a
	$(CC) -o $@ $(LDFLAGS) benchmark.o benchframework.o librabinkarp.a

test: test.o librabinkarp.a
	$(CC) -o $@ $(LDFLAGS) test.o librabinkarp.a -lmd

.PHONY: clean
clean:
	$(RM) $(BINARIES) *.a *.o *.s

benchframework.o: benchmark.h
benchmark.o: benchmark.h rabinkarp.h
rabinkarp_avx2.o: rabinkarp.h intpow.h
rabinkarp_dispatch.o: rabinkarp.h
rabinkarp_funcs.o: rabinkarp.h
rabinkarp_naive.o: rabinkarp.h
rabinkarp_neon.o: rabinkarp.h intpow.h
rabinkarp_scalar.o: rabinkarp.h intpow.h
test.o: rabinkarp.h
