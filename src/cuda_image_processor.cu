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
		
		// Calculate grayscale intensity
        	unsigned char gray =
            		0.114f * d_input[index] +
            		0.587f * d_input[index + 1] +
            		0.299f * d_input[index + 2];
		
		// Store grayscale intensity in all 3 channels
        	d_gray[index]     = gray;
        	d_gray[index + 1] = gray;
        	d_gray[index + 2] = gray;

        }
}



__global__ void blur_kernel(const unsigned char *input, unsigned char *output, int width,int height, int radius)
{
    int filter_size = 2 * radius + 1;
    int halo_pixel = radius;

    int tile_size = blockDim.x + 2 * halo_pixel;

    // 
    __shared__ unsigned char tile[16 + 2 * MAX_BLUR_RADIUS][16 + 2 * MAX_BLUR_RADIUS][3];
    
    // Thread coordinates inside the block
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Step 1: Load pixels from global memory into shared memory
    for(int y = ty; y < tile_size; y += blockDim.y)
    {
        for(int x = tx; x < tile_size; x += blockDim.x)
        {
            // Original image coordinates
            int globalx = blockIdx.x * blockDim.x + x - halo_pixel;
            int globaly = blockIdx.y * blockDim.y + y - halo_pixel;

            if(globalx >= 0 && globalx < width && globaly >= 0 && globaly < height)
            {
                int index = (globaly * width + globalx) * 3;

                tile[y][x][0] = input[index];
                tile[y][x][1] = input[index + 1];
                tile[y][x][2] = input[index + 2];
            }
            else
            {
                // Zero padding at image boundaries
                tile[y][x][0] = 0;
                tile[y][x][1] = 0;
                tile[y][x][2] = 0;
            }
        }
    }

    // Step 2: Wait until all threads finish loading
    __syncthreads();

    // Step 3: Calculate output image coordinates
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if(x < width && y < height)
    {
        // Corresponding center position in shared memory
        int sx = tx + halo_pixel;
        int sy = ty + halo_pixel;

        int fx, fy;

        int blue_sum = 0;
        int green_sum = 0;
        int red_sum = 0;

        // Step 4: Apply 7x7 box blur
        for(fy = 0; fy < filter_size; fy++)
        {
            for(fx = 0; fx < filter_size; fx++)
            {
                blue_sum += tile[sy + fy - halo_pixel][sx + fx - halo_pixel][0];

                green_sum += tile[sy + fy - halo_pixel][sx + fx - halo_pixel][1];

                red_sum += tile[sy + fy - halo_pixel][sx + fx - halo_pixel][2];
            }
        }

        // Step 5: Calculate average intensity
        int blue_avg = blue_sum / (filter_size * filter_size);
        int green_avg = green_sum / (filter_size * filter_size);
        int red_avg = red_sum / (filter_size * filter_size);

        // Step 6: Write blurred pixel into output image
        int index = (y * width + x) * 3;

        output[index] = blue_avg;
        output[index + 1] = green_avg;
        output[index + 2] = red_avg;
    }
}

/*
__global__
void blur_kernel(
    const unsigned char* d_input,
    unsigned char* d_blur,
    int width,
    int height,
    int radius)
{
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;

    int filter_size = 2 * radius + 1;
    int totalPixels = filter_size * filter_size;

    if (x < width && y < height)
    {
        int sumB = 0;
        int sumG = 0;
        int sumR = 0;

        for (int dy = -radius; dy <= radius; dy++)
        {
            for (int dx = -radius; dx <= radius; dx++)
            {
                int yy = y + dy;
                int xx = x + dx;

                if (xx >= 0 && xx < width &&
                    yy >= 0 && yy < height)
                {
                    int pixel = (xx + yy * width) * 3;

                    sumB += d_input[pixel];
                    sumG += d_input[pixel + 1];
                    sumR += d_input[pixel + 2];
                }
            }
        }

        int index = (x + width * y) * 3;

        d_blur[index]     = sumB / totalPixels;
        d_blur[index + 1] = sumG / totalPixels;
        d_blur[index + 2] = sumR / totalPixels;
    }
}
*/

/////=======================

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
                        dim3 block,
			int radius) {

	cudaEventRecord(start);
	
	blur_kernel<<<grid, block>>>(d_input, d_blur, width, height, radius);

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



