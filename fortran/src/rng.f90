!> Fast, reproducible, self-contained PRNG (xoshiro256 + Marsaglia polar Gaussian).
!> Uses only bitwise operations (ieor/ishft) so it is 100% standard Fortran 2008 with zero
!> signed-integer overflow undefined behaviour, and is re-entrant via `rng_state`.
module levisim_rng
    use levisim_constants, only: dp, i64
    implicit none
    private

    public :: rng_state, rng_seed, rng_uniform, rng_normal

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

    !> Pure bitwise xorshift64 step (zero signed-overflow UB) to expand a 64-bit seed.
    pure function xorshift64(x) result(z)
        integer(i64), intent(in) :: x
        integer(i64)             :: z
        z = x
        if (z == 0_i64) z = int(z'2545f4914f6cdd1d', i64)
        z = ieor(z, ishft(z, 13))
        z = ieor(z, ishft(z, -7))
        z = ieor(z, ishft(z, 17))
    end function xorshift64

    !> Initialise `state` deterministically from a 64-bit integer `seed`.
    subroutine rng_seed(state, seed)
        type(rng_state), intent(out) :: state
        integer(i64), intent(in)     :: seed
        integer(i64) :: x
        integer :: i

        x = ieor(seed, int(z'517cc1b727220a95', i64))
        do i = 1, 4
            x = xorshift64(x)
            state%s(i) = x
        end do
        ! Warm up state
        do i = 1, 16
            x = next_u64(state)
        end do
        state%has_spare = .false.
        state%spare = 0.0_dp
    end subroutine rng_seed

    !> Next 64-bit pseudo-random word using xoshiro256 state transition + bitwise mixing.
    function next_u64(state) result(res)
        type(rng_state), intent(inout) :: state
        integer(i64) :: res, t

        res = ieor(rotl(ieor(state%s(1), state%s(4)), 23), state%s(2))
        t   = ishft(state%s(2), 17)

        state%s(3) = ieor(state%s(3), state%s(1))
        state%s(4) = ieor(state%s(4), state%s(2))
        state%s(2) = ieor(state%s(2), state%s(3))
        state%s(1) = ieor(state%s(1), state%s(4))
        state%s(3) = ieor(state%s(3), t)
        state%s(4) = rotl(state%s(4), 45)
    end function next_u64

    !> Uniform double-precision variate in [0, 1).
    function rng_uniform(state) result(u)
        type(rng_state), intent(inout) :: state
        real(dp) :: u
        integer(i64) :: bits
        real(dp), parameter :: scale = 1.0_dp / real(ishft(1_i64, 53), dp)

        bits = ishft(next_u64(state), -11)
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
