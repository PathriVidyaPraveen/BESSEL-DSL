/* Driver for tests/run_opt_check.sh: runs the heat stencils of
 * mlir/test/opt_apply (heat1d.mlir, heat2d.mlir) once and prints a checksum
 * of the whole array. The optimized and the plain build must print exactly
 * the same numbers. The run time goes to stderr. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
typedef struct { double *a, *b; int64_t off, sz[2], st[2]; } M2;
typedef struct { double *a, *b; int64_t off, sz[3], st[3]; } M3;
void _mlir_ciface_heat1d(M2 *); void _mlir_ciface_heat2d(M3 *);
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}
int main(void){
  int T=200,N=2000; double *A=calloc((size_t)(T+1)*N,8);
  for(int t=0;t<=T;t++){A[(size_t)t*N]=1.0;A[(size_t)t*N+N-1]=2.0;}
  for(int i=1;i<N-1;i++) A[i]=sin(0.01*i);
  M2 m={A,A,0,{T+1,N},{N,1}}; double t0=now(); _mlir_ciface_heat1d(&m); double t1=now();
  double s=0; for(size_t k=0;k<(size_t)(T+1)*N;k++) s+=A[k]*(double)(k%7+1);
  int T2=40,N2=200; double *B=calloc((size_t)(T2+1)*N2*N2,8);
  for(int i=0;i<N2;i++)for(int j=0;j<N2;j++) B[i*N2+j]=cos(0.05*i)*sin(0.03*j);
  for(int t=1;t<=T2;t++) for(int i=0;i<N2;i++)for(int j=0;j<N2;j++) if(i==0||j==0||i==N2-1||j==N2-1) B[(size_t)t*N2*N2+i*N2+j]=B[i*N2+j];
  M3 m3={B,B,0,{T2+1,N2,N2},{N2*N2,N2,1}}; double t2=now(); _mlir_ciface_heat2d(&m3); double t3=now();
  double s2=0; for(size_t k=0;k<(size_t)(T2+1)*N2*N2;k++) s2+=B[k]*(double)(k%5+1);
  printf("heat1d checksum %.17g\nheat2d checksum %.17g\n",s,s2);
  fprintf(stderr,"time heat1d %.4f s heat2d %.4f s\n",t1-t0,t3-t2);
  return 0;}