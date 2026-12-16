!> Unified command-line interface for the `levisim` Fortran engine.
!>
!> Usage:
!>   levisim-fortran cavity [pairs|equal|random] [--method lam|hybrid] [--out DIR] [--seed N]
!>   levisim-fortran free-space [--steps N] [--dt-us DT] [--method rk4|heun|baoab] [--seed N]
program levisim_cli
    use, intrinsic :: iso_fortran_env, only: output_unit, error_unit
    use levisim_constants, only: dp, i64, pi, kB, eps0, c_light, m_air, kHz, nm, um, mW, mbar, us
    use levisim_cavity_spectra, only: cavity_system, deallocate_cavity_system, &
                                      compute_lam_spectra, compute_hybridisation_spectra
    use levisim_cavity_presets, only: build_comb_preset
    use levisim_free_space, only: free_space_params, integrate_kasdin_rk4, &
                                  integrate_heun, integrate_baoab
    implicit none

    integer :: nargs
    character(len=64) :: subcmd

    nargs = command_argument_count()
    if (nargs < 1) then
        call print_usage()
        stop 0
    end if

    call get_command_argument(1, subcmd)
    select case (trim(subcmd))
    case ('cavity')
        call run_cavity_cli(nargs)
    case ('free-space')
        call run_free_space_cli(nargs)
    case ('-h', '--help', 'help')
        call print_usage()
    case default
        write(error_unit, '(A,A)') 'Unknown command: ', trim(subcmd)
        call print_usage()
        stop 1
    end select

contains

    subroutine print_usage()
        write(output_unit, '(A)') 'levisim-fortran: modern Fortran engine for levisim'
        write(output_unit, '(A)') ''
        write(output_unit, '(A)') 'Usage:'
        write(output_unit, '(A)') '  levisim-fortran cavity [pairs|equal|random] [--method lam|hybrid] [--out DIR] [--seed N]'
        write(output_unit, '(A)') '  levisim-fortran free-space [--steps N] [--dt-us DT] [--method rk4|heun|baoab] [--seed N]'
    end subroutine print_usage

    subroutine run_cavity_cli(nargs)
        integer, intent(in) :: nargs
        character(len=64)   :: preset, method, arg, val
        character(len=256)  :: out_dir, path_xyz, path_opt
        integer(i64)        :: seed
        integer             :: i, n_omega, k, info, u_xyz, u_opt
        real(dp)            :: t0, t1
        type(cavity_system) :: sys
        real(dp), allocatable :: omega_grid(:), S_hh(:), S_het(:), S_pos(:,:), S_x1y1(:)

        preset  = 'pairs'
        method  = 'hybrid'
        out_dir = '.'
        seed    = 42_i64

        i = 2
        do while (i <= nargs)
            call get_command_argument(i, arg)
            select case (trim(arg))
            case ('pairs', 'equal', 'random')
                preset = trim(arg)
            case ('--method')
                i = i + 1
                if (i <= nargs) call get_command_argument(i, method)
            case ('--out')
                i = i + 1
                if (i <= nargs) call get_command_argument(i, out_dir)
            case ('--seed')
                i = i + 1
                if (i <= nargs) then
                    call get_command_argument(i, val)
                    read(val, *) seed
                end if
            case default
                write(error_unit, '(A,A)') 'Unknown cavity option: ', trim(arg)
                stop 1
            end select
            i = i + 1
        end do

        call build_comb_preset(trim(preset), sys, seed=seed)

        ! Match legacy frequency grid: 0.5 kHz .. 400.0 kHz in 0.5 kHz steps (800 points)
        n_omega = 800
        allocate(omega_grid(n_omega), S_hh(n_omega), S_het(n_omega), &
                 S_pos(sys%num_dims, n_omega), S_x1y1(n_omega))
        do k = 1, n_omega
            omega_grid(k) = 0.5_dp * real(k, dp) * kHz
        end do

        call cpu_time(t0)
        if (trim(method) == 'lam') then
            call compute_lam_spectra(sys, n_omega, omega_grid, S_hh, S_het, S_pos, S_x1y1, info)
        else if (trim(method) == 'hybrid') then
            call compute_hybridisation_spectra(sys, n_omega, omega_grid, S_hh, S_het, S_pos, S_x1y1, info)
        else
            write(error_unit, '(A,A)') 'Unknown method (use lam or hybrid): ', trim(method)
            stop 1
        end if
        call cpu_time(t1)

        if (info /= 0) then
            write(error_unit, '(A,I0)') 'LAPACK solver failed with INFO = ', info
            stop 1
        end if

        path_xyz = trim(out_dir) // '/FTanXYZ.dat'
        path_opt = trim(out_dir) // '/FTanOPT.dat'

        open(newunit=u_xyz, file=trim(path_xyz), status='replace', action='write')
        open(newunit=u_opt, file=trim(path_opt), status='replace', action='write')
        do k = 1, n_omega
            write(u_xyz, '(7ES16.8)') omega_grid(k) / kHz, &
                S_pos(1, k), S_pos(2, k), S_pos(3, k), S_pos(4, k), S_pos(5, k), S_pos(6, k)
            write(u_opt, '(3ES16.8)') omega_grid(k) / kHz, S_het(k), S_hh(k)
        end do
        close(u_xyz)
        close(u_opt)

        write(output_unit, '(A,A,A,A,A,I0,A,F8.3,A)') &
            'Cavity preset=', trim(preset), ' method=', trim(method), &
            ' n_omega=', n_omega, ' elapsed=', (t1 - t0) * 1.0e3_dp, ' ms'
        write(output_unit, '(A,A)') '  wrote: ', trim(path_xyz)
        write(output_unit, '(A,A)') '  wrote: ', trim(path_opt)

        call deallocate_cavity_system(sys)
    end subroutine run_cavity_cli

    subroutine run_free_space_cli(nargs)
        integer, intent(in) :: nargs
        character(len=64)   :: method, arg, val
        integer             :: i, num_steps
        integer(i64)        :: seed
        real(dp)            :: dt_us, dt, t0, t1
        real(dp)            :: power, lambda_m, wx0, wy0, r_b, rho_b, eps_r
        real(dp)            :: P_gas, T_gas, v_th, V_b, alpha0, rad, Gamma_th, S_th
        real(dp)            :: X0(6), G(6, 3), S(3), var_x, var_y, var_z
        type(free_space_params) :: p
        real(dp), allocatable   :: X_out(:,:)

        method    = 'rk4'
        num_steps = 100000
        dt_us     = 0.2_dp
        seed      = 2026_i64

        i = 2
        do while (i <= nargs)
            call get_command_argument(i, arg)
            select case (trim(arg))
            case ('--steps')
                i = i + 1
                if (i <= nargs) then
                    call get_command_argument(i, val)
                    read(val, *) num_steps
                end if
            case ('--dt-us')
                i = i + 1
                if (i <= nargs) then
                    call get_command_argument(i, val)
                    read(val, *) dt_us
                end if
            case ('--method')
                i = i + 1
                if (i <= nargs) call get_command_argument(i, method)
            case ('--seed')
                i = i + 1
                if (i <= nargs) then
                    call get_command_argument(i, val)
                    read(val, *) seed
                end if
            case default
                write(error_unit, '(A,A)') 'Unknown free-space option: ', trim(arg)
                stop 1
            end select
            i = i + 1
        end do

        ! Default free-space web-lab trap parameters
        power    = 485.0_dp * mW
        lambda_m = 1064.0_dp * nm
        wx0      = 0.9276_dp * um
        wy0      = 1.0679_dp * um
        r_b      = 60.1_dp * nm
        rho_b    = 1850.0_dp
        eps_r    = 1.98_dp
        P_gas    = 4.0e-3_dp * mbar
        T_gas    = 300.0_dp
        v_th     = sqrt(8.0_dp * kB * T_gas / (pi * m_air))

        V_b      = (4.0_dp / 3.0_dp) * pi * r_b**3
        p%m      = rho_b * V_b
        p%k_wave = 2.0_dp * pi / lambda_m
        p%wx0    = wx0
        p%wy0    = wy0
        p%zR     = pi * wx0 * wy0 / lambda_m
        p%wz0    = sqrt(2.0_dp) * p%zR
        p%E0     = sqrt(4.0_dp * power / (pi * c_light * eps0 * wx0 * wy0))
        alpha0   = 3.0_dp * V_b * eps0 * (eps_r - 1.0_dp) / (eps_r + 2.0_dp)
        rad      = (p%k_wave**3 / (6.0_dp * pi * eps0)) * alpha0
        p%re_alpha = alpha0 / (1.0_dp + rad * rad)
        p%im_alpha = alpha0 * rad / (1.0_dp + rad * rad)
        Gamma_th   = (1.0_dp + pi / 8.0_dp) * (1.0_dp / (rho_b * r_b)) * (m_air * v_th * P_gas / (kB * T_gas))
        p%gamma    = [Gamma_th + 2.1_dp * kHz, Gamma_th + 2.5_dp * kHz, Gamma_th + 0.2_dp * kHz]
        p%override_omega = .false.
        p%photon_recoil  = .false.

        X0 = 0.0_dp
        G  = 0.0_dp
        G(4, 1) = 1.0_dp
        G(5, 2) = 1.0_dp
        G(6, 3) = 1.0_dp
        S_th = 2.0_dp * p%m * Gamma_th * kB * T_gas
        S    = [S_th, S_th, S_th]
        dt   = dt_us * us

        allocate(X_out(6, num_steps + 1))
        call cpu_time(t0)
        if (trim(method) == 'rk4') then
            call integrate_kasdin_rk4(X0, p, 3, G, S, dt, num_steps, seed, X_out)
        else if (trim(method) == 'heun') then
            call integrate_heun(X0, p, 3, G, S, dt, num_steps, seed, X_out)
        else if (trim(method) == 'baoab') then
            call integrate_baoab(X0, p, 3, G, S, dt, num_steps, seed, X_out)
        else
            write(error_unit, '(A,A)') 'Unknown integrator (use rk4, heun, or baoab): ', trim(method)
            stop 1
        end if
        call cpu_time(t1)

        var_x = sum(X_out(1, :)**2) / real(num_steps + 1, dp)
        var_y = sum(X_out(2, :)**2) / real(num_steps + 1, dp)
        var_z = sum(X_out(3, :)**2) / real(num_steps + 1, dp)

        write(output_unit, '(A,A,A,I0,A,F8.3,A)') &
            'Free-space method=', trim(method), ' steps=', num_steps, &
            ' elapsed=', (t1 - t0) * 1.0e3_dp, ' ms'
        write(output_unit, '(A,3ES12.4)') '  RMS (x, y, z) [nm]: ', &
            sqrt(var_x) / nm, sqrt(var_y) / nm, sqrt(var_z) / nm
    end subroutine run_free_space_cli

end program levisim_cli
