#include <iostream>
#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
using namespace std;

#include "camera_capture.h"
#include "cuda_image_processor.h"
#include "cuda_opengl_interop.h"
#include "opengl_renderer.h"


// Available filter
enum class Filter
{	
    INVERSION = 1,
    GRAYSCALE = 2,
    BLUR = 3
};

// Draw the HUD text in BGR image(every sec.)
void drawHudImage(cv::Mat& hudImage, double fps, double kernelMs, double renderMs)
{
    // background color - black
    hudImage.setTo(cv::Scalar(0, 0, 0));

    char line[64];

    snprintf(line, sizeof(line), "FPS    : %.1f", fps);
    cv::putText(hudImage, line, cv::Point(10, 25),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 255, 0), 1, cv::LINE_AA);

    snprintf(line, sizeof(line), "Kernel : %.3f ms", kernelMs);
    cv::putText(hudImage, line, cv::Point(10, 47),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 255, 0), 1, cv::LINE_AA);

    snprintf(line, sizeof(line), "Render : %.3f ms", renderMs);
    cv::putText(hudImage, line, cv::Point(10, 74),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 255, 0), 1, cv::LINE_AA);
}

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


    const int channels = 3;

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
	
	
	const int maxWidth = 1920;
	const int maxHeight = 1080;

	const size_t maxBytes = maxWidth * maxHeight * channels;

	if (width > maxWidth || height > maxHeight)
	{
    		cout << "Unsupported initial resolution!" << endl;
	    	return -1;
	}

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
    if (!interop.createPBO(maxBytes))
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
    // 7. Create VAO, VBO and EBO...
    // ============================ 
    if (!renderer.createCube())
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
    		maxBytes,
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

    // ==============================
    // Create HUD overlay
    // ==============================

    const int HUD_WIDTH  = 260;
    const int HUD_HEIGHT = 90;

    if (!renderer.createHud(HUD_WIDTH, HUD_HEIGHT))
    {
        frame.release();
        cudaFreeHost(h_input);
        renderer.makeContextCurrent();
        interop.cleanup();
        renderer.cleanup();
        camera.releaseCamera();
        return -1;
    }

    // Small CPU image that holds the HUD text
    cv::Mat hudImage(HUD_HEIGHT, HUD_WIDTH, CV_8UC3);

    // Show zeros until the first measurement is ready
    drawHudImage(hudImage, 0.0, 0.0, 0.0);
    renderer.updateHud(hudImage.data);

    // ===============================================
    //cuda Event Creation(Calculating Execution Time)    
	initCudaEvents();


    // =========================================
    // 10. FRAME PROCESSING LOOP
    // =========================================

    unsigned char* d_output = nullptr;

   // Current box blur radius (3 = 7x7 blur, same as before)
    int blurRadius = 3;

    bool pboMapped = false;

    int exitCode = 0;

    	double totalCaptureTime = 0.0;
	double totalCudaTime = 0.0;
	double totalTextureTime = 0.0;
	double totalRenderTime = 0.0;
	double totalEventTime = 0.0;	
   	double totalKernelTime = 0.0;
	 
    	// FPS measurement variables
	int frameCount = 0;
	double fps = 0.0;
	double averageFrameTime = 0.0;
	auto startTime = chrono::steady_clock::now();
	
	int lastTestedFilter = 0;
	int lastTestedRadius = 0;

    while (!renderer.shouldClose())
    {
	    // Runtime resolution selection
		int resolution = renderer.getResolutionSelection();

		if (resolution != 0)
		{
    			int newWidth = 640;
    			int newHeight = 480;

    			if (resolution == 2)
    			{
        newWidth = 1280;
        newHeight = 720;
    }
    else if (resolution == 3)
    {
        newWidth = 1920;
        newHeight = 1080;
    }

	if (newWidth != width || newHeight != height)
    {
        cv::Mat testFrame;

        // Change camera resolution
        if (!camera.changeResolution(newWidth, newHeight, testFrame))
        {
            exitCode = -1;
            break;
        }

        // Get actual captured resolution
        width = testFrame.cols;
        height = testFrame.rows;

        // Validate frame
        if (width <= 0 || height <= 0 ||
            width > maxWidth || height > maxHeight ||
            testFrame.type() != CV_8UC3)
        {
            cout << "Unsupported frame!" << endl;
            exitCode = -1;
            break;
        }

        // Reuse existing mapped host memory
        frame = cv::Mat(height, width, CV_8UC3, h_input);

        // Resize texture
        if (!renderer.resizeTexture(width, height))
        {
            exitCode = -1;
            break;
        }

        // Update active memory sizes
        totalPixels = static_cast<size_t>(width) * height;
        inputBytes = totalPixels * 3;
        pboSize = totalPixels * channels;

        // Recalculate CUDA grid
        grid = dim3(
            (width + block.x - 1) / block.x,
            (height + block.y - 1) / block.y
        );

        cout << "Resolution: "
             << width << " x " << height << endl;
    }
}

	 // =========================================
    	 // Runtime filter selection
    	 // =========================================

    int newFilter = renderer.getFilterSelection();

    if (newFilter >= 1 && newFilter <= 3)
    {
        Filter requestedFilter =
            static_cast<Filter>(newFilter);

        // Change only if a different filter is selected
        if (requestedFilter != selectedFilter)
        {
            selectedFilter = requestedFilter;

            switch (selectedFilter)
            {
                case Filter::INVERSION:
                    cout << "Switched to Inversion" << endl;
                    break;

                case Filter::GRAYSCALE:
                    cout << "Switched to Grayscale" << endl;
                    break;

                case Filter::BLUR:
                    cout << "Switched to Box Blur" << endl;
                    break;
            }
        }
    }

    	// =========================================
        // Runtime blur radius adjustment
        // =========================================

        int radiusChange = renderer.getBlurRadiusChange();
	if (selectedFilter == Filter::BLUR)
	{
		int newRadius = blurRadius + radiusChange;

            // Allow only values between 1 and 7
            if (newRadius >= MIN_BLUR_RADIUS && newRadius <= MAX_BLUR_RADIUS && newRadius != blurRadius)
            {
                blurRadius = newRadius;

                int size = 2 * blurRadius + 1;

                cout << "Blur radius: " << blurRadius
                     << " (" << size << "x" << size << ")" << endl;
            }
	}


        // -------------------------------------
        // Step 1: Capture camera frame
        // -------------------------------------
	     auto captureStart = chrono::steady_clock::now();

            if (!camera.captureFrame(frame))
            {
                cout << "Frame capture failed!" << endl;

                exitCode = -1;
                break;
            }

	    auto captureEnd = chrono::steady_clock::now();

	totalCaptureTime += chrono::duration<double, milli>(
        			captureEnd - captureStart ).count();
	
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
	
	auto cudaStart = chrono::steady_clock::now();

        if (!interop.mapPBO(&d_output))
        {
            cout << "PBO mapping failed!" << endl;

            exitCode = -1;
            break;
        }

        pboMapped = true;
	
	auto cudaEnd = chrono::steady_clock::now();

	totalCudaTime += chrono::duration<double, milli>(
    			cudaEnd - cudaStart ).count();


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
                    block,
		    blurRadius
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
	totalKernelTime += executionTime;
/*
	if (lastTestedFilter != static_cast<int>(selectedFilter) ||
    			lastTestedRadius != blurRadius)
	{
    		cv::Mat gpuOutput(height, width, CV_8UC3);
    		cv::Mat cpuOutput;

    		// 1. Copy GPU output to CPU
    		cudaError_t copyError = cudaMemcpy(
        			gpuOutput.data,
        			d_output,
        			pboSize,
        			cudaMemcpyDeviceToHost
    		);

    		if (copyError != cudaSuccess)
    		{
        		cout << "GPU output copy failed!" << endl;
        		exitCode = -1;
        		break;
    		}

    		// 2. Generate CPU output
    		if (selectedFilter == Filter::INVERSION)
    		{
        		cv::bitwise_not(frame, cpuOutput);
    		}
    		else if (selectedFilter == Filter::GRAYSCALE)
    		{
        		cv::cvtColor(frame, cpuOutput, cv::COLOR_BGR2GRAY);
        		cv::cvtColor(cpuOutput, cpuOutput, cv::COLOR_GRAY2BGR);
    		}
    		else if (selectedFilter == Filter::BLUR)
    		{
        		int size = 2 * blurRadius + 1;

        		cv::blur(frame, cpuOutput,
                 	cv::Size(size, size),
                 	cv::Point(-1, -1),
                 	cv::BORDER_CONSTANT);
    		}

    		// 3. Compare CPU and GPU output
    		int mismatches = 0;

    		int tolerance = 1;

    		if (selectedFilter == Filter::INVERSION)
        	tolerance = 0;

    		for (size_t i = 0; i < pboSize; i++)
    		{
        		int difference = std::abs(
            		cpuOutput.data[i] - gpuOutput.data[i]
        	);

        	if (difference > tolerance)
        	{
            		mismatches++;
        	}
    	}	

    // 4. Display test results
    cout << "\n===== TP-02 FILTER VALIDATION =====" << endl;
    cout << "Filter: " << static_cast<int>(selectedFilter) << endl;
    cout << "Blur Radius: " << blurRadius << endl;
    cout << "Compared Values: " << pboSize << endl;
    cout << "Mismatched Values: " << mismatches << endl;

    if (mismatches == 0)
        cout << "Result: PASS" << endl;
    else
        cout << "Result: FAIL" << endl;

    cout << "===================================" << endl;

    lastTestedFilter = static_cast<int>(selectedFilter);
    lastTestedRadius = blurRadius;
}
*/
	//cout<< "Execution Time: " << executionTime << endl;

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
	
	auto textureStart = chrono::steady_clock::now();

        if (!renderer.updateTextureFromPBO(interop.getPBO()))
        {
            cout << "Texture update failed!" << endl;

            exitCode = -1;
            break;
        }

	auto textureEnd = chrono::steady_clock::now();

	totalTextureTime += chrono::duration<double, milli>(
    			    textureEnd - textureStart ).count();

        // Render processed image
	auto renderStart = chrono::steady_clock::now();

        renderer.render();

	auto renderEnd = chrono::steady_clock::now();

	totalRenderTime += chrono::duration<double, milli>(
    			   renderEnd - renderStart ).count();
        
        // -------------------------------------
        // Step 9: Process OpenGL window events
        // -------------------------------------
        auto eventStart = chrono::steady_clock::now();
	
	renderer.pollEvents();

	auto eventEnd = chrono::steady_clock::now();

	totalEventTime += chrono::duration<double, milli>(
    			  eventEnd - eventStart ).count();

	// ========================================
	// Complete application FPS measurement
	// ========================================

	// Count completed frame
	frameCount++;

	// Get current time
	auto currentTime = chrono::steady_clock::now();
	
	// Calculate elapsed time in seconds
	double elapsedTime = chrono::duration<double>(
			    currentTime - startTime
				).count();

	// Calculate FPS approximately every second
	if (elapsedTime >= 1.0)
	{
	    	fps = frameCount / elapsedTime;

	    	averageFrameTime =
	        	(elapsedTime * 1000.0) / frameCount;
		
	     	cout << fixed << setprecision(3);

    		cout << "\n========== PERFORMANCE ==========" << endl;

		cout << "Application FPS     : "<< fps << endl;

    		cout << "Avg Frame Time      : "<< averageFrameTime << " ms" << endl;

	    	cout << "Camera Capture Time : "
         			<< totalCaptureTime / frameCount << " ms" << endl;

    cout << "PBO Mapping Time     : "
         << totalCudaTime / frameCount << " ms" << endl;

	cout << "Avg Kernel Time     : "
     		<< totalKernelTime / frameCount
     		<< " ms" << endl;

    cout << "Texture Update Time : "
         << totalTextureTime / frameCount << " ms" << endl;

    cout << "OpenGL Render Time  : "
         << totalRenderTime / frameCount << " ms" << endl;

    cout << "Event Polling Time  : "
         << totalEventTime / frameCount << " ms" << endl;

    cout << "=================================" << endl;

        // ----- HUD: redraw the overlay text -----
    	drawHudImage(hudImage,
                 fps,
                 totalKernelTime / frameCount,
                 totalRenderTime / frameCount);

    	renderer.updateHud(hudImage.data);

    // Reset timing accumulators
    totalCaptureTime = 0.0;
    totalCudaTime = 0.0;
    totalTextureTime = 0.0;
    totalRenderTime = 0.0;
    totalEventTime = 0.0;
    totalKernelTime = 0.0;

    		// Reset for next measurement interval
    		frameCount = 0;

    		startTime = currentTime;
	}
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
