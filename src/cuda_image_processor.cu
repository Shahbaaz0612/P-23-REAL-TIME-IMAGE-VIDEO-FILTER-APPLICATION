#include "cuda_image_processor.h"

__global__
void inversion_kernel(const unsigned char* d_input, unsigned char* d_invert, int width, int height){

        int x = threadIdx.x + blockIdx.x * blockDim.x;
        int y = threadIdx.y + blockIdx.y * blockDim.y;

        if(x < width && y < height){
                int index = (y * width + x) * 3;

                d_invert[index] = 255 - d_input[index];
                d_invert[index + 1] = 255 - d_input[index + 1];
                d_invert[index + 2] = 255 - d_input[index + 2];
        }
}

__global__
void gray_kernel(const unsigned char* d_input, unsigned char* d_gray, int width, int height){

        int x = threadIdx.x + blockIdx.x * blockDim.x;
        int y = threadIdx.y + blockIdx.y * blockDim.y;

        if(x < width && y < height){

                int index = (y * width + x) * 3;
                int i = (y * width + x);

                d_gray[i] =  (0.114f * d_input[index]) + (0.587f * d_input[index+1]) + (0.299f * d_input[index+2]);
        }
}

__global__
void blur_kernel(const unsigned char* d_input, unsigned char* d_blur, int width, int height){

        int x = threadIdx.x + blockIdx.x * blockDim.x;
        int y = threadIdx.y + blockIdx.y * blockDim.y;

        if(x<width && y<height){

                int sumB = 0, sumG = 0, sumR = 0;
		int count = 0;

		for(int dy=-1; dy<=1; dy++){

			for(int dx = -1; dx <= 1; dx++){

                                int yy = y + dy;
                                int xx = x + dx;

                                if(xx>=0 && xx<width && yy>=0 && yy<height){

                                        int pixel = (xx + yy * width) * 3;

                                        sumB += d_input[pixel];
                                        sumG += d_input[pixel+1];
                                        sumR += d_input[pixel+2];
					count++;
                                }
                        }
                }

                int index = (x + width * y) * 3;
                d_blur[index] = sumB/count;
                d_blur[index+1] = sumG/count;
                d_blur[index+2] = sumR/count;
        }
}
	
cudaError_t launch_inversion_kernel(const unsigned char* d_input,
                             unsigned char* d_invert,
                             int width,
                             int height,
                             dim3 grid,
                             dim3 block) {
	
	cudaEventRecord(start);
        
	inversion_kernel<<<grid, block>>>(d_input, d_invert, width, height);

	cudaEventRecord(stop);

	return cudaGetLastError();
}

cudaError_t launch_gray_kernel(const unsigned char* d_input,
                        unsigned char* d_gray,
                        int width,
                        int height,
                        dim3 grid,
                        dim3 block) {

	cudaEventRecord(start);
        
	gray_kernel<<<grid, block>>>(d_input, d_gray, width, height);

	cudaEventRecord(stop);

	return cudaGetLastError();
}


cudaError_t launch_blur_kernel(const unsigned char* d_input,
                        unsigned char* d_blur,
                        int width,
                        int height,
                        dim3 grid,
                        dim3 block) {

	cudaEventRecord(start);
	
	blur_kernel<<<grid, block>>>(d_input, d_blur, width, height);

	cudaEventRecord(stop);

	return cudaGetLastError();
}

void initCudaEvents() {
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
}

void destroyCudaEvents() {
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

cudaEvent_t start, stop;
float executionTime = 0.0f;



