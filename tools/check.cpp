#include <string>
#include <cstdio>
#include <fstream>
extern void readData(std::string, double**, double**, int**, int*, int*, int*, double*);
extern void kMeansThread(double*, double*, int*, int, int, int, double);
int main() {
  int M, N, K, *labels;
  double *data, *centers, eps;
  readData("data.dat",&data,&centers,&labels,&M,&N,&K,&eps);
  kMeansThread(data,centers,labels,M,N,K,eps);
  std::ofstream output("full.bin",std::ios::binary);
  output.write(reinterpret_cast<char*>(labels), sizeof(int)*M);
  output.write(reinterpret_cast<char*>(centers), sizeof(double)*K*N);
  std::printf("checked %d labels and %d centroid coordinates\n",M,N*K);
  delete[] labels;
  delete[] centers;
  delete[] data;
  return !output;
}
