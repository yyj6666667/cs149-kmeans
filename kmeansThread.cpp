#include <algorithm>
#include <array>
#include <condition_variable>
#include <math.h>
#include <mutex>
#include <stdio.h>
#include <stdlib.h>
#include <thread>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

#include "CycleTimer.h"

using namespace std;

typedef struct {
  // Control work assignments
  int start, end;

  // Shared by all functions
  double *data;
  double *clusterCentroids;
  int *clusterAssignments;
  double *currCost;
  int M, N, K;
} WorkerArgs;


/**
 * Checks if the algorithm has converged.
 * 
 * @param prevCost Pointer to the K dimensional array containing cluster costs 
 *    from the previous iteration.
 * @param currCost Pointer to the K dimensional array containing cluster costs 
 *    from the current iteration.
 * @param epsilon Predefined hyperparameter which is used to determine when
 *    the algorithm has converged.
 * @param K The number of clusters.
 * 
 * NOTE: DO NOT MODIFY THIS FUNCTION!!!
 */
static bool stoppingConditionMet(double *prevCost, double *currCost,
                                 double epsilon, int K) {
  for (int k = 0; k < K; k++) {
    if (abs(prevCost[k] - currCost[k]) > epsilon)
      return false;
  }
  return true;
}

/**
 * Computes L2 distance between two points of dimension nDim.
 * 
 * @param x Pointer to the beginning of the array representing the first
 *     data point.
 * @param y Poitner to the beginning of the array representing the second
 *     data point.
 * @param nDim The dimensionality (number of elements) in each data point
 *     (must be the same for x and y).
 */
double dist(double *x, double *y, int nDim) {
  double accum = 0.0;
  for (int i = 0; i < nDim; i++) {
    accum += pow((x[i] - y[i]), 2);
  }
  return sqrt(accum);
}

// 只优化 Stage 1 的距离计算，Stage 3 仍使用原始 dist()。
static inline double assignmentDistance(double* x, double* y, int N) {
#if defined(__AVX2__) && defined(__FMA__)
  // SIMD：一条向量 FMA 累加 4 个维度的距离平方。
  auto accumulate4 = [x, y](__m256d sum, int n) {
    __m256d d = _mm256_sub_pd(_mm256_loadu_pd(x + n), _mm256_loadu_pd(y + n));
    return _mm256_fmadd_pd(d, d, sum);
  };

  // ILP：4 条独立的累加链，每轮处理 16 个维度。
  __m256d s0 = _mm256_setzero_pd();
  __m256d s1 = _mm256_setzero_pd();
  __m256d s2 = _mm256_setzero_pd();
  __m256d s3 = _mm256_setzero_pd();

  int n = 0;
  for (; n + 16 <= N; n += 16) {
    s0 = accumulate4(s0, n);
    s1 = accumulate4(s1, n + 4);
    s2 = accumulate4(s2, n + 8);
    s3 = accumulate4(s3, n + 12);
  }
  // N = 100 时，主循环处理 96 维，剩下 4 维在这里算完。
  for (; n + 4 <= N; n += 4)
    s0 = accumulate4(s0, n);

  // 先合并 4 个向量，再合并向量内的 4 个 lane。
  __m256d sum = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
  double lanes[4];
  _mm256_storeu_pd(lanes, sum);
  double total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
  for (; n < N; n++) {
    double d = x[n] - y[n];
    total += d * d;
  }
  return sqrt(total);
#else
  return dist(x, y, N);
#endif
}

// 每个线程只写自己的样本区间 [begin, end)，共享只读的质心。
static void assignRange(const WorkerArgs* args, int begin, int end) {
  for (int m = begin; m < end; m++) {
#if defined(__AVX2__) && defined(__FMA__)
    // 计算当前样本时，按缓存行预取后面第 8 个样本，不越过本线程的分区。
    constexpr int ahead = 8;
    constexpr int doublesPerLine = 64 / sizeof(double);
    if (end - m > ahead) {
      const double* next = args->data + size_t(m + ahead) * args->N;
      for (int n = 0; n < args->N; n += doublesPerLine)
        _mm_prefetch(reinterpret_cast<const char*>(next + n), _MM_HINT_T0);
    }
#endif

    double minDist = 1e30;
    int bestAssignment = -1;

    for (int k = args->start; k < args->end; k++) {
      double d = assignmentDistance(&args->data[m * args->N],
                                    &args->clusterCentroids[k * args->N], args->N);
      if (d < minDist) {
        minDist = d;
        bestAssignment = k;
      }
    }

    args->clusterAssignments[m] = bestAssignment;
  }
}

// 跨轮复用线程。每个线程始终用最新的质心处理自己的样本区间。
class AssignmentPool {
  static constexpr int P = 4;  // 主线程负责第 0 段
  const WorkerArgs* args;
  array<thread, P - 1> workers;
  mutex mtx;
  condition_variable workReady, allDone;
  unsigned round = 0;
  int remaining = 0;  // 本轮尚未完成的后台线程数
  bool stopping = false;

  void work(int id) {
    const long long M = args->M;
    int begin = M * id / P;
    int end = M * (id + 1) / P;
    assignRange(args, begin, end);
  }

  void workerLoop(int id) {
    unsigned seen = 0;  // 记住已领取的轮次，避免重复计算或错过通知。
    unique_lock<mutex> lock(mtx);
    while (true) {
      workReady.wait(lock, [&] { return stopping || round != seen; });
      if (stopping) return;
      seen = round;

      lock.unlock();
      work(id);
      lock.lock();

      if (--remaining == 0) allDone.notify_one();
    }
  }

  void shutdown() {
    {
      lock_guard<mutex> lock(mtx);
      stopping = true;
    }
    workReady.notify_all();
    for (auto& worker : workers)
      if (worker.joinable()) worker.join();
  }

public:
  explicit AssignmentPool(const WorkerArgs* args) : args(args) {
    try {
      for (int id = 1; id < P; id++)
        workers[id - 1] = thread(&AssignmentPool::workerLoop, this, id);
    } catch (...) {
      shutdown();
      throw;
    }
  }

  ~AssignmentPool() { shutdown(); }

  void computeAssignments() {
    {
      lock_guard<mutex> lock(mtx);
      remaining = P - 1;
      round++;
    }
    workReady.notify_all();
    work(0);

    // 全部样本分配完毕，主线程才能更新质心。
    unique_lock<mutex> lock(mtx);
    allDone.wait(lock, [&] { return remaining == 0; });
  }
};

/**
 * Given the cluster assignments, computes the new centroid locations for
 * each cluster.
 */
void computeCentroids(WorkerArgs *const args) {
  int *counts = new int[args->K];

  // Zero things out
  for (int k = 0; k < args->K; k++) {
    counts[k] = 0;
    for (int n = 0; n < args->N; n++) {
      args->clusterCentroids[k * args->N + n] = 0.0;
    }
  }


  // Sum up contributions from assigned examples
  for (int m = 0; m < args->M; m++) {
    int k = args->clusterAssignments[m];
    for (int n = 0; n < args->N; n++) {
      args->clusterCentroids[k * args->N + n] +=
          args->data[m * args->N + n];
    }
    counts[k]++;
  }

  // Compute means
  for (int k = 0; k < args->K; k++) {
    counts[k] = max(counts[k], 1); // prevent divide by 0
    for (int n = 0; n < args->N; n++) {
      args->clusterCentroids[k * args->N + n] /= counts[k];
    }
  }

  delete[] counts;
}

/**
 * Computes the per-cluster cost. Used to check if the algorithm has converged.
 */
void computeCost(WorkerArgs *const args) {
  double *accum = new double[args->K];

  // Zero things out
  for (int k = 0; k < args->K; k++) {
    accum[k] = 0.0;
  }

  // Sum cost for all data points assigned to centroid
  for (int m = 0; m < args->M; m++) {
    int k = args->clusterAssignments[m];
    accum[k] += dist(&args->data[m * args->N],
                     &args->clusterCentroids[k * args->N], args->N);
  }

  // Update costs
  for (int k = args->start; k < args->end; k++) {
    args->currCost[k] = accum[k];
  }

  delete[] accum;
}

/**
 * Computes the K-Means algorithm, using std::thread to parallelize the work.
 *
 * @param data Pointer to an array of length M*N representing the M different N 
 *     dimensional data points clustered. The data is layed out in a "data point
 *     major" format, so that data[i*N] is the start of the i'th data point in 
 *     the array. The N values of the i'th datapoint are the N values in the 
 *     range data[i*N] to data[(i+1) * N].
 * @param clusterCentroids Pointer to an array of length K*N representing the K 
 *     different N dimensional cluster centroids. The data is laid out in
 *     the same way as explained above for data.
 * @param clusterAssignments Pointer to an array of length M representing the
 *     cluster assignments of each data point, where clusterAssignments[i] = j
 *     indicates that data point i is closest to cluster centroid j.
 * @param M The number of data points to cluster.
 * @param N The dimensionality of the data points.
 * @param K The number of cluster centroids.
 * @param epsilon The algorithm is said to have converged when
 *     |currCost[i] - prevCost[i]| < epsilon for all i where i = 0, 1, ..., K-1
 */
void kMeansThread(double *data, double *clusterCentroids, int *clusterAssignments,
               int M, int N, int K, double epsilon) {

  // Used to track convergence
  double *prevCost = new double[K];
  double *currCost = new double[K];

  // The WorkerArgs array is used to pass inputs to and return output from
  // functions.
  WorkerArgs args;
  args.data = data;
  args.clusterCentroids = clusterCentroids;
  args.clusterAssignments = clusterAssignments;
  args.currCost = currCost;
  args.M = M;
  args.N = N;
  args.K = K;
  args.start = 0;
  args.end = K;

  // Initialize arrays to track cost
  for (int k = 0; k < K; k++) {
    prevCost[k] = 1e30;
    currCost[k] = 0.0;
  }

  /* Main K-Means Algorithm Loop */
  AssignmentPool pool(&args);
  int iter = 0;
  while (!stoppingConditionMet(prevCost, currCost, epsilon, K)) {
    // Update cost arrays (for checking convergence criteria)
    for (int k = 0; k < K; k++) {
      prevCost[k] = currCost[k];
    }

    pool.computeAssignments();
    computeCentroids(&args);
    computeCost(&args);

    iter++;
  }

  delete[] currCost;
  delete[] prevCost;
}
