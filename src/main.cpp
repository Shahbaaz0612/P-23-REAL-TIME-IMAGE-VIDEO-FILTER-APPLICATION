#include <iostream>
#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>

#include "camera_capture.h"
#include "cuda_image_processor.h"
#include "cuda_opengl_interop.h"
#include "opengl_renderer.h"

using namespace std;


// Available filter
enum class Filter
{	
    INVERSION = 1,
    GRAYSCALE = 2,
    BLUR = 3
};

int main()
{
	cudaError_t mappingError = cudaSetDeviceFlags(cudaDeviceMapHost);

	if (mappingError != cudaSuccess)
	{
    		cout << "Failed to enable host memory mapping: "
         		<< cudaGetErrorString(mappingError) << endl;
    		return -1;
	}
	
    // =========================================
    // 1. SELECT FILTER
    // =========================================

    int choice;

    cout << "\n======================================" << endl;
    cout << "   CUDA IMAGE VIDEO FILTER APPLICATION" << endl;
    cout << "======================================" << endl;


  //  cout << "0. Original" << endl;
    cout << "1. Image Inversion" << endl;
    cout << "2. Grayscale" << endl;
    cout << "3. Box Blur" << endl;

    cout << "\nSelect Filter: ";

    if (!(cin >> choice) || choice < 1 || choice > 3)
    {
        cout << "Invalid filter selection!" << endl;
        return -1;
    }

    Filter selectedFilter = static_cast<Filter>(choice);


    // Determine output channels

    int channels = (selectedFilter == Filter::GRAYSCALE) ? 1 : 3;


    cout << "\nSelected Filter: ";

    if (selectedFilter == Filter::INVERSION)
        cout << "Image Inversion" << endl;

    else if (selectedFilter == Filter::GRAYSCALE)
        cout << "Grayscale" << endl;

    else
        cout << "Box Blur" << endl;


    // =========================================
    // 2. INITIALIZE CAMERA
    // =========================================

    CameraCapture camera;

    if (!camera.openCamera(0))
    {
        return -1;
    }


    // Capture first frame

    cv::Mat frame;

    if (!camera.captureFrame(frame))
    {
        cout << "Initial frame capture failed!" << endl;

        camera.releaseCamera();

        return -1;
    }


    // Verify input format

    if (frame.type() != CV_8UC3)
    {
        cout << "Camera must provide BGR CV_8UC3 frames!" << endl;

        camera.releaseCamera();

        return -1;
    }


    // Get image dimensions

    int width = frame.cols;

    int height = frame.rows;


    // =========================================
    // 3. CALCULATE MEMORY REQUIREMENTS
    // =========================================

    size_t totalPixels = static_cast<size_t>(width) * height;


    // Camera input is always BGR (3 channels)

    size_t inputBytes = totalPixels * 3;


    // Output memory depends on selected filter

    size_t pboSize = totalPixels * channels;


    cout << "\nImage Width: " << width << endl;
    cout << "Image Height: " << height << endl;

    cout << "Input Memory: " << inputBytes << " bytes" << endl;

    cout << "PBO Memory: " << pboSize << " bytes" << endl;


    // =================================================
    // 4. INITIALIZE OPENGL(window and context creation)
    // =================================================

    OpenGLRenderer renderer;

    if (!renderer.initialize(width, height, channels))
    {
        cout << "OpenGL initialization failed!" << endl;

        camera.releaseCamera();

        return -1;
    }


    // =========================================
    // 5. CREATE AND REGISTER PBO
    // =========================================

    CudaGLInterop interop;

    // Make OpenGL context current
    renderer.makeContextCurrent();


    // Create PBO and allocate memory
    if (!interop.createPBO(pboSize))
    {
        cout << "PBO creation failed!" << endl;

        renderer.cleanup();

        camera.releaseCamera();

        return -1;
    }


    // Register PBO with CUDA
    if (!interop.registerPBOWithCUDA())
    {
        cout << "PBO registration failed!" << endl;

        interop.cleanup();

        renderer.cleanup();

        camera.releaseCamera();

        return -1;
    }
    
    // ====================================
    // 6. Create OpenGL texture
    // ====================================

        if (!renderer.createTexture())
        {       
            interop.cleanup();
            renderer.cleanup();
            camera.releaseCamera();
            return -1;
        }

    
    // ============================ 
    // 7. Create VAO and VBO..
    // ============================ 
    if (!renderer.createQuad())
    {
    	interop.cleanup();
        renderer.cleanup();
        camera.releaseCamera();
        return -1;
    }

    
    // =========================================
    // 8. CUDA INPUT MEMORY ALLOCATION
    // =========================================

    	unsigned char* h_input = nullptr;
	unsigned char* d_input = nullptr;

	// Allocate mapped pinned host memory
	cudaError_t err = cudaHostAlloc(
    		(void**)&h_input,
    		inputBytes,
    		cudaHostAllocMapped
	);

	if (err != cudaSuccess)
	{
   		 cout << "Mapped memory allocation failed: "
         	 << cudaGetErrorString(err) << endl;

    		interop.cleanup();
    		renderer.cleanup();
    		camera.releaseCamera();
    		return -1;
	}

	// Get CUDA-accessible pointer
	err = cudaHostGetDevicePointer(
    		(void**)&d_input,
    		h_input,
    		0
    	);

	if (err != cudaSuccess)
	{
    		cout << "Failed to obtain device pointer: "
         		<< cudaGetErrorString(err) << endl;

    		cudaFreeHost(h_input);

    		interop.cleanup();
    		renderer.cleanup();
    		camera.releaseCamera();
    		return -1;
	}
	
	frame = cv::Mat( height, width, CV_8UC3, h_input );
	
	cout << "\n===== Mapped Memory Information =====" << endl;

	cout << "Host Pointer: "
    		<< static_cast<void*>(h_input) << endl;

	cout << "Device Pointer: "
     		<< static_cast<void*>(d_input) << endl;

	cout << "OpenCV Frame Pointer: "
     		<< static_cast<void*>(frame.data) << endl;

	cout << "Allocated Memory: "
     		<< inputBytes << " bytes" << endl; 


    // =========================================
    // 9. CONFIGURE CUDA GRID AND BLOCK
    // =========================================

    dim3 block(16, 16);

    dim3 grid(
        (width + block.x - 1) / block.x,
        (height + block.y - 1) / block.y
    );


    cout << "\nCUDA initialization completed!" << endl;
    cout << "Starting frame processing..." << endl;

    
    // ==============================
    // 10. Create shader program
    // ==============================
    
    if (!renderer.createShaderProgram()) {
    	frame.release();
    	cudaFreeHost(h_input);
    	renderer.makeContextCurrent();
    	interop.cleanup();
    	renderer.cleanup();
    	camera.releaseCamera();
    	return -1;
    }


    //cuda Event Creation(Calculating Execution Time)    
	initCudaEvents();


    // =========================================
    // 10. FRAME PROCESSING LOOP
    // =========================================

    unsigned char* d_output = nullptr;

    bool pboMapped = false;

    int exitCode = 0;


    while (!renderer.shouldClose())
    {
        // -------------------------------------
        // Step 1: Capture camera frame
        // -------------------------------------

            if (!camera.captureFrame(frame))
            {
                cout << "Frame capture failed!" << endl;

                exitCode = -1;
                break;
            }
	
	// Verify mapped memory and frame format	
	if ( frame.data != h_input ||
    		frame.cols != width ||
    		frame.rows != height ||
    		frame.type() != CV_8UC3 ||
    		frame.step != static_cast<size_t>(width) * 3 )
	{
    		cout << "Camera did not reuse the mapped buffer!" << endl;
    		exitCode = -1;
    		break;
	}

	
/*	cv::imshow("Original", frame);
	if(cv::waitKey(1) == 27){
	       	break;
        }
*/
	
        // -------------------------------------
        // Step 3: Map PBO
        // -------------------------------------

        if (!interop.mapPBO(&d_output))
        {
            cout << "PBO mapping failed!" << endl;

            exitCode = -1;
            break;
        }

        pboMapped = true;


        // -------------------------------------
        // Step 4: Launch selected CUDA kernel
        // -------------------------------------

        cudaError_t kernelError = cudaSuccess;


        switch (selectedFilter)
        {
            case Filter::INVERSION:

                kernelError = launch_inversion_kernel(
                    d_input,
                    d_output,
                    width,
                    height,
                    grid,
                    block
                );

                break;


            case Filter::GRAYSCALE:

                kernelError = launch_gray_kernel(
                    d_input,
                    d_output,
                    width,
                    height,
                    grid,
                    block
                );

                break;


            case Filter::BLUR:

                kernelError = launch_blur_kernel(
                    d_input,
                    d_output,
                    width,
                    height,
                    grid,
                    block
                );

                break;
        }


        if (kernelError != cudaSuccess)
        {
            cout << "Kernel launch failed: "
                 << cudaGetErrorString(kernelError) << endl;

            exitCode = -1;
            break;
        }


        // ----------------------------------------------------------
        // Step 5: Synchronize CUDA & Calculate kernel execution time
        // ----------------------------------------------------------
        err = cudaEventSynchronize(stop);

        if (err != cudaSuccess)
        {
            cout << "CUDA kernel execution failed: "
                 << cudaGetErrorString(err) << endl;

            exitCode = -1;
            break;
        }

	cudaEventElapsedTime(&executionTime, start, stop);

	cout<< "Execution Time: " << executionTime << endl;

        // -------------------------------------
        // Step 6: Unmap PBO
        // -------------------------------------
        if (!interop.unmapPBO())
        {
            cout << "PBO unmapping failed!" << endl;

            exitCode = -1;
            break;
        }

        pboMapped = false;


        // -------------------------------------
        // Step 8: Update OpenGL texture from PBO
        // -------------------------------------
        if (!renderer.updateTextureFromPBO(interop.getPBO()))
        {
            cout << "Texture update failed!" << endl;

            exitCode = -1;
            break;
        }

        // Render processed image
        renderer.render();
        
        // -------------------------------------
        // Step 9: Process OpenGL window events
        // -------------------------------------
        renderer.pollEvents();
    }


    // =========================================
    // 11. CLEANUP
    // =========================================

    cout << "\nReleasing resources..." << endl;


    // Unmap PBO if it is still mapped
    if (pboMapped)
    {
        cudaDeviceSynchronize();

        if (interop.unmapPBO())
        {
            pboMapped = false;
        }
    }
	
	// Release cv::Mat reference
	frame.release();

    // Free CUDA input memory
    if (h_input != nullptr)
    {
        cudaFreeHost(h_input);

        h_input = nullptr;
        d_input = nullptr;
    }

	
    //destroy cuda Events
    destroyCudaEvents();

    // Cleanup CUDA-OpenGL interoperability
    renderer.makeContextCurrent();

    interop.cleanup();


    // Release camera
    camera.releaseCamera();


    // Cleanup OpenGL resources
    renderer.cleanup();


    cout << "Application terminated!" << endl;

    return exitCode;
}
