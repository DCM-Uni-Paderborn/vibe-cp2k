! Fixed-cell, unconstrained velocity Verlet using the MiMiC library.
! One driver rank, one QM client and one MM client. Internal atomic units.
program coupled_md
   use mpi_f08
   use iso_fortran_env, only: dp => real64
   use ieee_arithmetic, only: ieee_is_finite
   use mimic
   implicit none
   type(MPI_Comm) :: group
   integer :: i, n, steps, step, unit, count, ierr, rank, first, label
   integer, allocatable :: species(:), elements(:), bonds(:, :), angles(:, :)
   real(dp), allocatable :: masses(:), pos(:, :), force(:, :), velocity(:, :), mass(:), lengths(:), values(:)
   real(dp) :: dt, energy, kinetic, cell(3, 3)
   real(dp), parameter :: fs = 0.024188843265857_dp, amu = 1822.888486209_dp
   character(len=256) :: arg
   logical :: resume

   call MPI_Init(ierr)
   group = MPI_COMM_WORLD
   call mimic_initialize(group)
   call MPI_Comm_size(group, count)
   call MPI_Comm_rank(group, rank)
   if (count /= 1 .or. rank /= 0) call fail("Use one MiMiC driver rank")
   call get_command_argument(1, arg)
   read(arg, *, iostat=ierr) steps
   if (ierr /= 0 .or. steps < 0) call fail("Invalid step count")
   call get_command_argument(2, arg)
   read(arg, *, iostat=ierr) dt
   if (ierr /= 0 .or. .not. ieee_is_finite(dt) .or. dt <= 0) call fail("Invalid time step")
   dt = dt/fs
   call mimic_initialize_simulation("mimic.toml")
   call mimic_get_system_data(species, elements, masses)
   call mimic_get_constraints(bonds, lengths, angles, values)
   if (allocated(lengths)) then
      if (size(lengths) /= 0) call fail("Use an unconstrained topology")
   end if
   if (allocated(values)) then
      if (size(values) /= 0) call fail("Use an unconstrained topology")
   end if
   call mimic_get_simulation_box(cell)
   n = size(species)
   if (n < 1 .or. any(species < 1) .or. any(species > size(masses))) call fail("Invalid species")
   allocate(pos(3, n), force(3, n), velocity(3, n), mass(n))
   mass = amu*masses(species)
   if (any(mass <= 0) .or. .not. all(ieee_is_finite(mass))) call fail("Use massive particles")
   call mimic_get_positions(pos)
   velocity = 0.0_dp
   first = 0
   inquire(file="mimic.initial", exist=resume)
   if (resume) then
      open(newunit=unit, file="mimic.initial", status="old", action="read")
      read(unit, *) count, first
      if (count /= n .or. first < 0) call fail("Invalid initial state")
      do i = 1, n
         read(unit, *) label, pos(:, i), velocity(:, i)
         if (label /= elements(species(i))) call fail("Initial state order differs")
      end do
      close(unit)
   end if
   open(newunit=unit, file="mimic.frames", status="new", action="write")
   write(unit, *) n, dt, cell
   do step = 0, steps
      if (.not. all(ieee_is_finite(pos)) .or. .not. all(ieee_is_finite(velocity))) call fail("Invalid initial state")
      call mimic_set_positions(pos)
      call mimic_set_velocities(velocity)
      call mimic_run_calculation(first + step)
      call mimic_get_energies(energy)
      call mimic_get_forces(force)
      if (.not. ieee_is_finite(energy) .or. .not. all(ieee_is_finite(force))) call fail("Invalid energy or force")
      if (step > 0) velocity = velocity + 0.5_dp*dt*force/spread(mass, 1, 3)
      kinetic = 0.5_dp*sum(mass*sum(velocity**2, dim=1))
      call mimic_set_conserved_energy(energy + kinetic)
      write(unit, *) first + step, energy, kinetic
      do i = 1, n
         write(unit, *) elements(species(i)), pos(:, i), velocity(:, i), force(:, i)
      end do
      flush(unit)
      velocity = velocity + 0.5_dp*dt*force/spread(mass, 1, 3)
      pos = pos + dt*velocity
   end do
   close(unit)
   call mimic_finalize()
   call MPI_Finalize(ierr)
contains
   subroutine fail(message)
      character(len=*), intent(in) :: message
      print *, message
      call MPI_Abort(MPI_COMM_WORLD, 1, ierr)
   end subroutine
end program
