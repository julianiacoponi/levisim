!> Fast, reproducible, self-contained PRNG (xoshiro256++ + Marsaglia polar Gaussian).
!>
!> Implements the standard xoshiro256++ generator of Blackman & Vigna,
!> "Scrambled Linear Pseudorandom Number Generators", ACM Trans. Math. Softw. 47(4),
!> Article 36 (2021), DOI: 10.1145/3460772. The state is seeded with SplitMix64 (Steele, Lea &
!> Flood, OOPSLA 2014, DOI: 10.1145/2660193.2660195), as they recommend, so that the streams of
!> neighbouring seeds (the runs 0, 1, 2, ... of an ensemble) are uncorrelated.
!>
!> Modular 64-bit unsigned addition (`u64_add`, via 32-bit halves) and multiplication (`u64_mul`)
!> are written so that every operation is 100% standard Fortran 2008 with zero signed-integer
!> overflow undefined behaviour, and state is fully re-entrant via `rng_state`.
module levisim_rng
    use levisim_constants, only: dp, i64
    implicit none
    private

    public :: rng_state, rng_seed, rng_next_u64, rng_uniform, rng_normal

    type :: rng_state
        integer(i64) :: s(4) = [ &
            int(z'123456789abcdef0', i64), &
            int(z'0fedcba987654321', i64), &
            int(z'5a5a5a5a5a5a5a5a', i64), &
            int(z'3c3c3c3c3c3c3c3c', i64) ]
        logical  :: has_spare = .false.
        real(dp) :: spare     = 0.0_dp
    end type rng_state

contains

    pure function rotl(x, k) result(res)
        integer(i64), intent(in) :: x
        integer, intent(in)      :: k
        integer(i64)             :: res
        res = ior(ishft(x, k), ishft(x, k - 64))
    end function rotl

    !> Exact modular 64-bit unsigned addition (a + b) mod 2^64 without signed-integer overflow.
    pure function u64_add(a, b) result(res)
        integer(i64), intent(in) :: a, b
        integer(i64)             :: res
        integer(i64), parameter  :: mask32 = int(z'00000000ffffffff', i64)
        integer(i64)             :: a_lo, b_lo, a_hi, b_hi, sum_lo, sum_hi

        a_lo   = iand(a, mask32)
        b_lo   = iand(b, mask32)
        a_hi   = ishft(a, -32)
        b_hi   = ishft(b, -32)
        sum_lo = a_lo + b_lo
        sum_hi = a_hi + b_hi + ishft(sum_lo, -32)
        res    = ior(iand(sum_lo, mask32), ishft(sum_hi, 32))
    end function u64_add

    !> Exact modular 64-bit unsigned product (a * b) mod 2^64: the sum of a * 2^k over the bits k of b.
    pure function u64_mul(a, b) result(res)
        integer(i64), intent(in) :: a, b
        integer(i64)             :: res
        integer                  :: k

        res = 0_i64
        do k = 0, 63
            if (btest(b, k)) res = u64_add(res, ishft(a, k))
        end do
    end function u64_mul

    !> Initialise `state` with four consecutive words of SplitMix64 started at the 64-bit integer `seed`.
    subroutine rng_seed(state, seed)
        type(rng_state), intent(out) :: state
        integer(i64), intent(in)     :: seed
        integer(i64) :: x, z
        integer :: i

        x = seed
        do i = 1, 4
            x = u64_add(x, int(z'9e3779b97f4a7c15', i64))
            z = u64_mul(ieor(x, ishft(x, -30)), int(z'bf58476d1ce4e5b9', i64))
            z = u64_mul(ieor(z, ishft(z, -27)), int(z'94d049bb133111eb', i64))
            state%s(i) = ieor(z, ishft(z, -31))
        end do
        state%has_spare = .false.
        state%spare = 0.0_dp
    end subroutine rng_seed

    !> Next 64-bit pseudo-random word using xoshiro256++:
    !>   result = rotl(s[0] + s[3], 23) + s[0]  (mod 2^64)
    !> Blackman & Vigna, ACM Trans. Math. Softw. 47(4), Article 36 (2021).
    function rng_next_u64(state) result(res)
        type(rng_state), intent(inout) :: state
        integer(i64) :: res, t

        res = u64_add(rotl(u64_add(state%s(1), state%s(4)), 23), state%s(1))
        t   = ishft(state%s(2), 17)

        state%s(3) = ieor(state%s(3), state%s(1))
        state%s(4) = ieor(state%s(4), state%s(2))
        state%s(2) = ieor(state%s(2), state%s(3))
        state%s(1) = ieor(state%s(1), state%s(4))
        state%s(3) = ieor(state%s(3), t)
        state%s(4) = rotl(state%s(4), 45)
    end function rng_next_u64

    !> Uniform double-precision variate in [0, 1).
    function rng_uniform(state) result(u)
        type(rng_state), intent(inout) :: state
        real(dp) :: u
        integer(i64) :: bits
        real(dp), parameter :: scale = 1.0_dp / real(ishft(1_i64, 53), dp)

        bits = ishft(rng_next_u64(state), -11)
        u = real(bits, dp) * scale
    end function rng_uniform

    !> Standard normal N(0, 1) variate via the Marsaglia polar method.
    function rng_normal(state) result(z)
        type(rng_state), intent(inout) :: state
        real(dp) :: z, u, v, s, fac

        if (state%has_spare) then
            z = state%spare
            state%has_spare = .false.
            return
        end if

        do
            u = 2.0_dp * rng_uniform(state) - 1.0_dp
            v = 2.0_dp * rng_uniform(state) - 1.0_dp
            s = u * u + v * v
            if (s > 0.0_dp .and. s < 1.0_dp) exit
        end do

        fac = sqrt(-2.0_dp * log(s) / s)
        state%spare = v * fac
        state%has_spare = .true.
        z = u * fac
    end function rng_normal

end module levisim_rng
