#ifndef UTILS
#define UTILS

#include <iostream>

#include <atomic>
#include <thread>
#include <chrono>
#include <stdio.h>
#include <nvml.h>

#define PRECISION 1e-10f

namespace {
	std::atomic<bool> g_pwr_run{false};
	std::atomic<unsigned int> g_pwr_max_mw{0};   // mW
	std::thread g_pwr_th;
	nvmlDevice_t g_pwr_dev;
	bool g_pwr_active = false;
	bool g_nvml_ok = false;

	std::atomic<bool> monitoring(false);
	unsigned int max_sm_utilization = 0;
}

// 监控线程函数
void monitor_sm_utilization(int device_id) {
    nvmlDevice_t device;
    nvmlDeviceGetHandleByIndex(device_id, &device);
    
    while (monitoring) {
        nvmlUtilization_t utilization;
        if (nvmlDeviceGetUtilizationRates(device, &utilization) == NVML_SUCCESS) {
            if (utilization.gpu > max_sm_utilization) {
                max_sm_utilization = utilization.gpu;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

// 开始监控函数
void start_sm_monitoring(int device_id) {
    nvmlInit();
    max_sm_utilization = 0;
    monitoring = true;
    std::thread monitor_thread(monitor_sm_utilization, device_id);
    monitor_thread.detach();
}

// 停止监控并返回最大SM使用率
unsigned int stop_sm_monitoring() {
    monitoring = false;
    std::this_thread::sleep_for(std::chrono::milliseconds(50)); // 等待监控线程结束
    nvmlShutdown();
    return max_sm_utilization;
}
	
// 开始记录：默认 GPU 2，采样周期默认 5ms
inline void begin_power_recording(int gpu_index = 3, int interval_ms = 5) {
	if (g_pwr_active) return; // 防止重复开启
	g_pwr_active = true;
	g_pwr_max_mw.store(0, std::memory_order_relaxed);

	nvmlReturn_t r = nvmlInit();
	if (r != NVML_SUCCESS) { g_nvml_ok = false; return; }
	if (nvmlDeviceGetHandleByIndex(gpu_index, &g_pwr_dev) != NVML_SUCCESS) { g_nvml_ok = false; nvmlShutdown(); return; }
	g_nvml_ok = true;

	g_pwr_run.store(true, std::memory_order_relaxed);
	g_pwr_th = std::thread([interval_ms]() {
		while (g_pwr_run.load(std::memory_order_relaxed)) {
			unsigned int mw = 0;
			if (nvmlDeviceGetPowerUsage(g_pwr_dev, &mw) == NVML_SUCCESS) {
				unsigned int cur = g_pwr_max_mw.load(std::memory_order_relaxed);
				while (mw > cur && !g_pwr_max_mw.compare_exchange_weak(cur, mw, std::memory_order_relaxed)) {}
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(interval_ms));
		}
	});
}

// 结束记录：返回区间内最大功耗（W）；失败返回 -1
inline double end_power_recording() {
	if (!g_pwr_active) return -1.0;
	g_pwr_active = false;

	if (g_pwr_th.joinable()) {
		g_pwr_run.store(false, std::memory_order_relaxed);
		g_pwr_th.join();
	}

	double max_w = -1.0;
	if (g_nvml_ok) {
		max_w = g_pwr_max_mw.load(std::memory_order_relaxed) / 1000.0;
		nvmlShutdown();
		g_nvml_ok = false;
	}
	return max_w;
}

/*Print computing device properties*/
void printDeviceProp(const cudaDeviceProp &prop)    //&2.2
{
	printf("Device Name : %s.\n", prop.name);
	printf("totalGlobalMem : %ld.\n", prop.totalGlobalMem);
	printf("sharedMemPerBlock : %ld.\n", prop.sharedMemPerBlock);
	printf("regsPerBlock : %d.\n", prop.regsPerBlock);
	printf("warpSize : %d.\n", prop.warpSize);
	printf("memPitch : %ld.\n", prop.memPitch);
	printf("maxThreadsPerBlock : %d.\n", prop.maxThreadsPerBlock);
	printf("maxThreadsDim[0 - 2] : %d %d %d.\n", prop.maxThreadsDim[0], prop.maxThreadsDim[1], prop.maxThreadsDim[2]);
	printf("maxGridSize[0 - 2] : %d %d %d.\n", prop.maxGridSize[0], prop.maxGridSize[1], prop.maxGridSize[2]);
	printf("totalConstMem : %ld.\n", prop.totalConstMem);
	printf("major.minor : %d.%d.\n", prop.major, prop.minor);
	printf("clockRate : %d.\n", prop.clockRate);
	printf("textureAlignment : %ld.\n", prop.textureAlignment);
	printf("deviceOverlap : %d.\n", prop.deviceOverlap);
	printf("multiProcessorCount : %d.\n\n", prop.multiProcessorCount);

	printf("maxThreadsPerMultiProcessor : %d\n", prop.maxThreadsPerMultiProcessor);
	printf("sharedMemPerMultiprocessor : %d\n", prop.sharedMemPerMultiprocessor);
	printf("regsPerMultiprocessor : %d\n", prop.regsPerMultiprocessor);
}


/*Obtain computing device information and initialize the computing device*/
bool initCUDA()
{
	int count;
	cudaGetDeviceCount(&count);
	if (count == 0)
	{
		printf("There is no device.\n");
		return false;
	}
    else
    {
        printf("Find the device successfully.\n");
    }
	int i;
	for (i = 0; i < count; i++)
	{
		cudaDeviceProp prop;
		cudaGetDeviceProperties(&prop, i);
		// printf("index:%d\n", i);
		//printDeviceProp(prop);
	}
	//set its value between 0 and 7 if there are 8 v100
	cudaSetDevice(2);   
	return true;
}

void setCUDAConfig()
{
	if(cudaDeviceSetSharedMemConfig(cudaSharedMemBankSizeEightByte) != cudaSuccess)  //&2.2
        printf("Error");
    else
        printf("Bank size has been set successfully.\n");
}

//dim3 dimBlock0(width0 / 2, width0 / 2, 1);
__global__ void generate_roundRobin_64(int *dev_roundRobin, int n)
{ //  n = width / 2; 16-32
	__shared__ int firstLineOfRoundRobin[63];
	__shared__ int tempRoundRobin[63][63];
	if (threadIdx.y == 0)
	{
		firstLineOfRoundRobin[threadIdx.x] = 2 * threadIdx.x;
		tempRoundRobin[0][threadIdx.x] = 2 * threadIdx.x;
		if (threadIdx.x < (n - 1))
		{
			firstLineOfRoundRobin[threadIdx.x + n] = 2 * n - 3 - 2 * threadIdx.x;
			tempRoundRobin[0][threadIdx.x + n] = 2 * n - 3 - 2 * threadIdx.x;
		}
	}
	__syncthreads();

	if (threadIdx.y > 0)
	{
		//dev_roundRobin[threadIdx.y * 2 * k + threadIdx.x] = firstLineOfRoundRobin[(threadIdx.x + 2 * k - 1 - threadIdx.y) % (2 * k - 1)];
		tempRoundRobin[threadIdx.y][threadIdx.x] = firstLineOfRoundRobin[(threadIdx.x + 2 * n - 1 - threadIdx.y) % (2 * n - 1)];
		if (threadIdx.x < (n - 1))
		{
			tempRoundRobin[threadIdx.y][threadIdx.x + n] = firstLineOfRoundRobin[(threadIdx.x + n + 2 * n - 1 - threadIdx.y) % (2 * n - 1)];
		}
	}
	if (threadIdx.y < (n - 1))
	{
		tempRoundRobin[threadIdx.y + n][threadIdx.x] = firstLineOfRoundRobin[(threadIdx.x + 2 * n - 1 - threadIdx.y - n) % (2 * n - 1)];
		if (threadIdx.x < (n - 1))
		{
			tempRoundRobin[threadIdx.y + n][threadIdx.x + n] = firstLineOfRoundRobin[(threadIdx.x + n + 2 * n - 1 - threadIdx.y - n) % (2 * n - 1)];
		}
	}
	__syncthreads();

	dev_roundRobin[threadIdx.y * 2 * n + threadIdx.x] = tempRoundRobin[threadIdx.y][threadIdx.x];
	if (threadIdx.x < (n - 1))
	{
		dev_roundRobin[threadIdx.y * 2 * n + threadIdx.x + n + 1] = tempRoundRobin[threadIdx.y][threadIdx.x + n];
	}
	if (threadIdx.y < (n - 1))
	{
		dev_roundRobin[(threadIdx.y + n) * 2 * n + threadIdx.x] = tempRoundRobin[threadIdx.y + n][threadIdx.x];
		if (threadIdx.x < (n - 1))
		{
			dev_roundRobin[(threadIdx.y + n) * 2 * n + threadIdx.x + n + 1] = tempRoundRobin[threadIdx.y + n][threadIdx.x + n];
		}
	}
	if (threadIdx.x == 0)
	{
		dev_roundRobin[threadIdx.y * 2 * n + n] = 2 * n - 1;
		if (threadIdx.y < (n - 1))
		{
			dev_roundRobin[(threadIdx.y + n) * 2 * n + n] = 2 * n - 1;
		}
	}
	__syncthreads();
}

// dimBlock(32, 32, 1);
__global__ void generate_roundRobin_128(int *dev_roundRobin, int n)
{
	// if(threadIdx.x==0&&threadIdx.y==0)
	// 	printf("hello!!!!\n");
	int i = threadIdx.x;
	int j = threadIdx.y;
	int tid = i*32 + j;
	__shared__ int firstline[1024];

	if(tid < n)
		firstline[tid] = tid*2 - (tid<n/2 ? 0 : ((tid - n/2) * 4 + 1));
	
	while(i<n-1)
	{
		while(j<n)
		{
			int flag = (j - i + n) % n;
			int picked = flag;
			if(flag <= n/2)
			{
				if(j > n/2 || flag == n/2)
					picked = (flag - 1 + n) % n;
				else if(j < flag)
					picked = (flag - 1 + n) % n;
			}
			else if(j>n/2 && j<flag)
				picked = (flag - 1 + n) % n;
			if(j==n/2)
				picked = j;
			dev_roundRobin[i*n+j] = firstline[picked];
			j += 32;
		}
		j = threadIdx.y;
		i += 32;
	}
}

int orth_matrix_verify(float* m, int size, int tag=0){
    float sum = 0;
    for(int i=0; i<size; i++){
        for(int j=0; j<size; j++){
            sum = 0;
            for(int k=0; k<size; k++){
                sum += m[i*size + k] * m[j*size + k];
            }
			if(i!=j && (sum-0>PRECISION || 0-sum>PRECISION)){
				printf("matrix %d is not orthogonal\n", tag);
				return 0;
			}
        }
    }
	printf("matrix %d is orthogonal\n", tag);
	return 1;
}

// <<<1, 1024>>> // less than 1024
__global__ void transform(float *dev_A0, float* dev_A1, int height, int width){
	int tid = threadIdx.x;
	int bid = blockIdx.x;	// batch index
	for(int i=0; i<height; i++){
		if(tid < width)
			dev_A1[bid*height*width + i*width + tid] = dev_A0[bid*height*width + tid*height + i];
	}
}

#endif