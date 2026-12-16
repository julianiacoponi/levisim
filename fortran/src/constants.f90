!> Physical constants, working precision, and unit conversions matching `levisim.core`.
module levisim_constants
    use, intrinsic :: iso_fortran_env, only: dp => real64, i64 => int64
    implicit none
    public

    ! Mathematical constants
    real(dp), parameter :: pi     = 3.1415926535897932384626433832795_dp
    real(dp), parameter :: two_pi = 2.0_dp * pi
    complex(dp), parameter :: imag_i = cmplx(0.0_dp, 1.0_dp, kind=dp)
    complex(dp), parameter :: c_zero = cmplx(0.0_dp, 0.0_dp, kind=dp)
    complex(dp), parameter :: c_one  = cmplx(1.0_dp, 0.0_dp, kind=dp)

    ! SI physical constants (CODATA 2022, the digits of levisim.core.constants)
    real(dp), parameter :: hbar    = 1.0545718176461565e-34_dp   !< Reduced Planck constant [J*s]
    real(dp), parameter :: c_light = 299792458.0_dp              !< Speed of light [m/s]
    real(dp), parameter :: kB      = 1.380649e-23_dp             !< Boltzmann constant [J/K]
    real(dp), parameter :: eps0    = 8.8541878188e-12_dp         !< Vacuum permittivity [F/m]
    real(dp), parameter :: m_air   = 4.8e-26_dp                  !< Air molecule mass [kg]

    ! Unit conversions to SI / angular frequency
    real(dp), parameter :: Hz      = two_pi                      !< 1 Hz in rad/s
    real(dp), parameter :: kHz     = 1.0e3_dp * Hz               !< 1 kHz in rad/s
    real(dp), parameter :: MHz     = 1.0e6_dp * Hz               !< 1 MHz in rad/s
    real(dp), parameter :: deg_rad = pi / 180.0_dp               !< 1 degree in rad
    real(dp), parameter :: cm      = 1.0e-2_dp                   !< 1 cm in m
    real(dp), parameter :: um      = 1.0e-6_dp                   !< 1 um in m
    real(dp), parameter :: nm      = 1.0e-9_dp                   !< 1 nm in m
    real(dp), parameter :: mW      = 1.0e-3_dp                   !< 1 mW in W
    real(dp), parameter :: mbar    = 100.0_dp                    !< 1 mbar in Pa
    real(dp), parameter :: us      = 1.0e-6_dp                   !< 1 us in s

    ! Kasdin (1995) 4-stage stochastic Runge-Kutta coefficients (Proc. IEEE 83, 802-827)
    real(dp), parameter :: kasdin_q(4) = [ &
        3.99956364361748_dp, &
        1.64524970733585_dp, &
        1.59330355118722_dp, &
        0.26330006501868_dp ]
    real(dp), parameter :: kasdin_a21 =  0.66667754298442_dp
    real(dp), parameter :: kasdin_a31 =  0.63493935027993_dp
    real(dp), parameter :: kasdin_a32 =  0.00342761715422_dp
    real(dp), parameter :: kasdin_a41 = -2.32428921184321_dp
    real(dp), parameter :: kasdin_a42 =  2.69723745129487_dp
    real(dp), parameter :: kasdin_a43 =  0.29093673271592_dp
    real(dp), parameter :: kasdin_alpha(4) = [ &
        0.25001351164789_dp, &
        0.67428574806272_dp, &
       -0.00831795169360_dp, &
        0.08401868181222_dp ]

end module levisim_constants
