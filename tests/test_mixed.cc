/*
  mptensor - Parallel Library for Tensor Network Methods

  Copyright 2016 Satoshi Morita

  mptensor is free software: you can redistribute it and/or modify it
  under the terms of the GNU Lesser General Public License as
  published by the Free Software Foundation, either version 3 of the
  License, or (at your option) any later version.

  mptensor is distributed in the hope that it will be useful, but
  WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
  Lesser General Public License for more details.

  You should have received a copy of the GNU Lesser General Public
  License along with mptensor.  If not, see
  <https://www.gnu.org/licenses/>.
*/

/*!
  \file   test_mixed.cc
  \brief  Test mixed LAPACK/ScaLAPACK operations (only when MPI is enabled)
*/

#ifndef _NO_MPI

#include <cassert>
#include <cmath>
#include <iostream>

#include <mptensor/mptensor.hpp>

#include "functions.hpp"
#include "mpi_tool.hpp"
#include "timer.hpp"
#include "typedef.hpp"

namespace tests {

using namespace mptensor;

using TensorD_lapack = Tensor<lapack::Matrix, double>;
using TensorD_scalapack = Tensor<scalapack::Matrix, double>;

//! Test mixed tensordot: LAPACK * ScaLAPACK and ScaLAPACK * LAPACK
void test_mixed_tensordot(const mpi_comm &comm, int L, std::ostream &ostrm) {
  const double EPS = 1.0e-10;
  Timer time0, time1;
  int mpirank;
  int mpisize;
  bool mpiroot;
  mpi_info(comm, mpirank, mpisize, mpiroot);

  int N0 = L;
  int N1 = L + 1;
  int N2 = L + 2;
  int N3 = L + 3;
  int M = L + 4;
  int K = L + 5;

  // LAPACK tensor A (replicated on all ranks)
  TensorD_lapack A_lapack(Shape(N0, M, N1, K));
  Shape shape_A = A_lapack.shape();
  for (size_t i = 0; i < A_lapack.local_size(); ++i) {
    Index index = A_lapack.global_index(i);
    double val = func4_1(index, shape_A);
    A_lapack.set_value(index, val);
  }

  // ScaLAPACK tensor B
  TensorD_scalapack B_dist(comm, Shape(K, N2, M, N3));
  Shape shape_B = B_dist.shape();
  for (size_t i = 0; i < B_dist.local_size(); ++i) {
    Index index = B_dist.global_index(i);
    double val = func4_2(index, shape_B);
    B_dist.set_value(index, val);
  }

  time0.now();

  // Mixed: tensordot(LAPACK, ScaLAPACK)
  TensorD_scalapack C_mix1 = tensordot(A_lapack, B_dist, Axes(1, 3), Axes(2, 0));
  // Mixed: tensordot(ScaLAPACK, LAPACK) - convert A to ScaLAPACK for reference
  TensorD_scalapack A_dist(comm, A_lapack);
  TensorD_scalapack C_ref = tensordot(A_dist, B_dist, Axes(1, 3), Axes(2, 0));

  time1.now();

  double error = 0.0;
  for (size_t i = 0; i < C_mix1.local_size(); ++i) {
    Index index = C_mix1.global_index(i);
    double v_mix;
    double v_ref;
    C_mix1.get_value(index, v_mix);
    C_ref.get_value(index, v_ref);
    if (error < fabs(v_mix - v_ref)) error = fabs(v_mix - v_ref);
  }

  double max_error = mpi_reduce_max(error, comm);
  if (mpiroot) {
    ostrm << "========================================\n"
          << "tensordot mixed (LAPACK * ScaLAPACK)\n"
          << "[N0, N1, N2, N3] = [" << N0 << ", " << N1 << ", " << N2 << ", "
          << N3 << "] M= " << M << " K= " << K << "\n"
          << "Error= " << max_error << "\n"
          << "Time= " << time1 - time0 << " [sec]\n"
          << "========================================" << std::endl;
  }
  assert(max_error < EPS);
  mpi_barrier(comm);
}

//! Test mixed trace(LAPACK, ScaLAPACK)
void test_mixed_trace(const mpi_comm &comm, int L, std::ostream &ostrm) {
  const double EPS = 1.0e-10;
  int mpirank;
  int mpisize;
  bool mpiroot;
  mpi_info(comm, mpirank, mpisize, mpiroot);

  int N0 = L;
  int N1 = L + 1;
  int N2 = L + 2;
  int N3 = L + 3;

  TensorD_lapack A_lapack(Shape(N0, N1, N2, N3));
  Shape shape_A = A_lapack.shape();
  for (size_t i = 0; i < A_lapack.local_size(); ++i) {
    Index index = A_lapack.global_index(i);
    A_lapack.set_value(index, func4_1(index, shape_A));
  }

  TensorD_scalapack B_dist(comm, Shape(N2, N1, N3, N0));
  Shape shape_B = B_dist.shape();
  for (size_t i = 0; i < B_dist.local_size(); ++i) {
    Index index = B_dist.global_index(i);
    B_dist.set_value(index, func4_2(index, shape_B));
  }

  double val_mix = trace(A_lapack, B_dist, Axes(0, 3, 2, 1), Axes(3, 2, 0, 1));
  TensorD_scalapack A_dist(comm, A_lapack);
  double val_ref = trace(A_dist, B_dist, Axes(0, 3, 2, 1), Axes(3, 2, 0, 1));

  double error = std::abs(val_mix - val_ref);
  double max_error = mpi_reduce_max(error, comm);
  if (mpiroot) {
    ostrm << "========================================\n"
          << "trace mixed (LAPACK, ScaLAPACK)\n"
          << "Error= " << max_error << "\n"
          << "========================================" << std::endl;
  }
  assert(max_error < EPS);
  mpi_barrier(comm);
}

}  // namespace tests

#endif  // _NO_MPI
