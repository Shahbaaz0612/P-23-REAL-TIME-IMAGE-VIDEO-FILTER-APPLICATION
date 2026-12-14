#ifndef CUDA_IMAGE_PROCESSOR_H
#define CUDA_IMAGE_PROCESSOR_H

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#define MIN_BLUR_RADIUS 1
#define MAX_BLUR_RADIUS 7

extern cudaEvent_t start, stop;
extern float executionTime;

void initCudaEvents();

void destroyCudaEvents();

cudaError_t launch_inversion_kernel(const unsigned char* d_input,
                             unsigned char* d_invert,
                             int width,
                             int height,
                             dim3 grid,
                             dim3 block);

cudaError_t launch_gray_kernel(const unsigned char* d_input,
                        unsigned char* d_gray,
                        int width,
                        int height,
                        dim3 grid,
                        dim3 block);

cudaError_t launch_blur_kernel(const unsigned char* d_input,
                        unsigned char* d_blur,
                        int width,
                        int height,
                        dim3 grid,
                        dim3 block,
			int radius);


#endif
