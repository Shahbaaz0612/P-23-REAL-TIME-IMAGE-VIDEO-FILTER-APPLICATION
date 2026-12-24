#include "opengl_renderer.h"
#include <iostream>
using namespace std;

//========================= openGL window and context creation =============================

bool OpenGLRenderer::initialize( int width, int height, int channels)
{
    if (width <= 0 || height <= 0)
    {
        cout << "Invalid image dimensions!" << endl;
        return false;
    }
    if (channels != 1 && channels != 3)
    {
        cout << "Invalid channel count!" << endl;
        return false;
    }

    this->width = width;
    this->height = height;
    this->channels = channels;

    // Initialize GLFW
    if (!glfwInit())
    {
        cout << "GLFW initialization failed!" << endl;
        return false;
    }
    glfwInitialized = true;

    // Request OpenGL 3.3
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(
        GLFW_OPENGL_PROFILE,
        GLFW_OPENGL_CORE_PROFILE
    );

    // Create window
    window = glfwCreateWindow(
        width,
        height,
        "CUDA Image Filter",
        nullptr,
        nullptr
    );

    if (!window)
    {
        cout << "OpenGL window creation failed!" << endl;
        cleanup();
        return false;
    }

    // Make OpenGL context current
    glfwMakeContextCurrent(window);

    // Initialize GLEW
    if (glewInit() != GLEW_OK)
    {
        cout << "GLEW initialization failed!" << endl;
        cleanup();
        return false;
    }
	
    // Enable depth testing
	glEnable(GL_DEPTH_TEST);


    cout << "OpenGL initialized successfully!" << endl;


  /*  // Create texture
    if (!createTexture())
    {
        cleanup();
        return false;
    }
*/
    return true;
}

//======================================= creating openGL Textures ================================

bool OpenGLRenderer::createTexture()
{
    // Generate texture ID
    glGenTextures(1, &texture);

    // Bind texture
    glBindTexture(GL_TEXTURE_2D, texture);

    // Texture filtering
    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_MIN_FILTER,
        GL_LINEAR
    );

    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_MAG_FILTER,
        GL_LINEAR
    );

    // Texture wrapping
    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_WRAP_S,
        GL_CLAMP_TO_EDGE
    );

    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_WRAP_T,
        GL_CLAMP_TO_EDGE
    );

    // Set pixel alignment
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);

    // Allocate texture storage based on channels
    if (channels == 1)
    {
        // Grayscale texture
        glTexImage2D(
            GL_TEXTURE_2D,
            0,
            GL_R8,
            width,
            height,
            0,
            GL_RED,
            GL_UNSIGNED_BYTE,
            nullptr
        );
    }
    else
    {
        // RGB texture for inversion and blur
        glTexImage2D(
            GL_TEXTURE_2D,
            0,
            GL_RGB8,
            width,
            height,
            0,
            GL_RGB,
            GL_UNSIGNED_BYTE,
            nullptr
        );
    }

    // Unbind texture
    glBindTexture(GL_TEXTURE_2D, 0);

    cout << "OpenGL texture created successfully!" << endl;

    return true;
}

//============================ updating Textures using PBO ===========================

bool OpenGLRenderer::updateTextureFromPBO(GLuint pbo)
{
    if (pbo == 0 || texture == 0)
    {
        cout << "Invalid PBO or texture!" << endl;
        return false;
    }

    // Make OpenGL context current
    makeContextCurrent();

    // Bind PBO
    glBindBuffer(
        GL_PIXEL_UNPACK_BUFFER,
        pbo
    );

    // Bind texture
    glBindTexture(
        GL_TEXTURE_2D,
        texture
    );

    // Set alignment to 1 byte
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);

    // Select pixel format
    GLenum format;
    if (channels == 1)
    {
        format = GL_RED;
    }
    else
    {
        format = GL_BGR;
    }

    // Update texture using PBO data
    glTexSubImage2D(
        GL_TEXTURE_2D,
        0,
        0,
        0,
        width,
        height,
        format,
        GL_UNSIGNED_BYTE,
        nullptr
    );

    // Unbind PBO
    glBindBuffer(
        GL_PIXEL_UNPACK_BUFFER,
        0
    );

    // Unbind texture
    glBindTexture(
        GL_TEXTURE_2D,
        0
    );

    GLenum err = glGetError();

    if (err != GL_NO_ERROR)
    {
        cout << "Texture update failed. OpenGL error: " << err << endl;
        return false;
    }

    return true;
}

//================================ VAO and VBO creation ==================================

bool OpenGLRenderer::createCube()
{

    // Cube vertex Position and texture coordinates
float vertices[] = {
 // Front (+Z)
 -0.5f,-0.5f, 0.5f,  0,1,
  0.5f,-0.5f, 0.5f,  1,1,
  0.5f, 0.5f, 0.5f,  1,0,
 -0.5f, 0.5f, 0.5f,  0,0,
 // Back (-Z)
  0.5f,-0.5f,-0.5f,  0,1,
 -0.5f,-0.5f,-0.5f,  1,1,
 -0.5f, 0.5f,-0.5f,  1,0,
  0.5f, 0.5f,-0.5f,  0,0,
 // Left (-X)
 -0.5f,-0.5f,-0.5f,  0,1,
 -0.5f,-0.5f, 0.5f,  1,1,
 -0.5f, 0.5f, 0.5f,  1,0,
 -0.5f, 0.5f,-0.5f,  0,0,
 // Right (+X)
  0.5f,-0.5f, 0.5f,  0,1,
  0.5f,-0.5f,-0.5f,  1,1,
  0.5f, 0.5f,-0.5f,  1,0,
  0.5f, 0.5f, 0.5f,  0,0,
 // Top (+Y)
 -0.5f, 0.5f, 0.5f,  0,1,
  0.5f, 0.5f, 0.5f,  1,1,
  0.5f, 0.5f,-0.5f,  1,0,
 -0.5f, 0.5f,-0.5f,  0,0,
 // Bottom (-Y)
 -0.5f,-0.5f,-0.5f,  0,1,
  0.5f,-0.5f,-0.5f,  1,1,
  0.5f,-0.5f, 0.5f,  1,0,
 -0.5f,-0.5f, 0.5f,  0,0,
};

//indices - 2 triangles each face..
unsigned int indices[] = {
     0,  1,  2,   2,  3,  0,   // front
     4,  5,  6,   6,  7,  4,   // back
     8,  9, 10,  10, 11,  8,   // left
    12, 13, 14,  14, 15, 12,   // right
    16, 17, 18,  18, 19, 16,   // top
    20, 21, 22,  22, 23, 20    // bottom
};

    // Generate VAO
    glGenVertexArrays(1, &VAO);

    glBindVertexArray(VAO);

    // Generate VBO
    glGenBuffers(1, &VBO);

    glBindBuffer(GL_ARRAY_BUFFER, VBO);

    // Copy vertex data into VBO
    glBufferData(
        GL_ARRAY_BUFFER,
        sizeof(vertices),
        vertices,
        GL_STATIC_DRAW
    );

    // Generate and bind EBO
    glGenBuffers(1, &EBO);

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, EBO);

    // Copy index data into EBO
    glBufferData(
        GL_ELEMENT_ARRAY_BUFFER,
        sizeof(indices),
        indices,
        GL_STATIC_DRAW
    );


    // Position attribute
    glVertexAttribPointer(
        0,
        3,
        GL_FLOAT,
        GL_FALSE,
        5 * sizeof(float),
        (void*)0
    );

    glEnableVertexAttribArray(0);

    // Texture coordinate attribute
    glVertexAttribPointer(
        1,
        2,
        GL_FLOAT,
        GL_FALSE,
        5 * sizeof(float),
        (void*)(3 * sizeof(float))
    );

    glEnableVertexAttribArray(1);

    // Unbind VBO and VAO
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    glBindVertexArray(0);

    cout << "VAO, VBO and EBO created successfully!" << endl;

    return true;
}

//================================ SHADER CREATION ==================================

bool OpenGLRenderer::createShaderProgram()
{
    // ==============================
    // VERTEX SHADER SOURCE
    // ==============================
    const char* vertexShaderSource = R"(

        #version 330 core

        layout(location = 0) in vec3 aPosition;

        layout(location = 1) in vec2 aTexCoord;

        out vec2 TexCoord;

	uniform mat4 uMVP;

        void main()
        {
            gl_Position = uMVP * vec4(aPosition, 1.0);

            TexCoord = aTexCoord;
        }

    )";

    // ==============================
    // FRAGMENT SHADER SOURCE
    // ==============================
    const char* fragmentShaderSource = R"(

        #version 330 core

        in vec2 TexCoord;

        out vec4 FragColor;

        uniform sampler2D imageTexture;

        uniform int isGray;

        void main()
        {
            vec4 pixel = texture(imageTexture, TexCoord);

            if (isGray == 1)
            {
                FragColor = vec4(
                    pixel.r,
                    pixel.r,
                    pixel.r,
                    1.0
                );
            }
            else
            {
		FragColor = vec4(pixel.rgb, 1.0);
            }
        }

    )";

    // =================================
    // CREATE VERTEX SHADER
    // =================================
    GLuint vertexShader = glCreateShader(GL_VERTEX_SHADER);

    glShaderSource(
        vertexShader,
        1,
        &vertexShaderSource,
        nullptr
    );

    glCompileShader(vertexShader);

    GLint success;

    glGetShaderiv(
        vertexShader,
        GL_COMPILE_STATUS,
        &success
    );

    if (!success)
    {
        char infoLog[512];

        glGetShaderInfoLog(
            vertexShader,
            512,
            nullptr,
            infoLog
        );

        cout << "Vertex shader compilation failed: "
             << infoLog << endl;

        glDeleteShader(vertexShader);

        return false;
    }

    // =================================
    // CREATE FRAGMENT SHADER
    // =================================
    GLuint fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);

    glShaderSource(
        fragmentShader,
        1,
        &fragmentShaderSource,
        nullptr
    );

    glCompileShader(fragmentShader);

    glGetShaderiv(
        fragmentShader,
        GL_COMPILE_STATUS,
        &success
    );

    if (!success)
    {
        char infoLog[512];

        glGetShaderInfoLog(
            fragmentShader,
            512,
            nullptr,
            infoLog
        );

        cout << "Fragment shader compilation failed: "
             << infoLog << endl;

        glDeleteShader(vertexShader);

        glDeleteShader(fragmentShader);

        return false;
    }


    // =================================
    // CREATE SHADER PROGRAM
    // =================================
    shaderProgram = glCreateProgram();

    glAttachShader(shaderProgram, vertexShader);

    glAttachShader(shaderProgram, fragmentShader);

    glLinkProgram(shaderProgram);

    glGetProgramiv(
        shaderProgram,
        GL_LINK_STATUS,
        &success
    );


    // Deleting shader object after linking
    glDeleteShader(vertexShader);

    glDeleteShader(fragmentShader);

    if (!success)
    {
        char infoLog[512];

        glGetProgramInfoLog(
            shaderProgram,
            512,
            nullptr,
            infoLog
        );

        cout << "Shader linking failed: "
             << infoLog << endl;

        glDeleteProgram(shaderProgram);

        shaderProgram = 0;

        return false;
    }


    // =================================
    // GET UNIFORM LOCATIONS
    // =================================
    textureLocation = glGetUniformLocation(
        shaderProgram,
        "imageTexture"
    );

    grayLocation = glGetUniformLocation(
        shaderProgram,
        "isGray"
    );
	
    mvpLocation = glGetUniformLocation(
    	shaderProgram,
    	"uMVP"
    );

    // Set texture unit 0
    glUseProgram(shaderProgram);
    
    glUniform1i(textureLocation, 0);

    glUseProgram(0);


    cout << "Shaders compiled and linked successfully!" << endl;

    return true;
}

// ============================================================================================================
// Runtime filter selection
// ======================================

int OpenGLRenderer::getFilterSelection() const
{
    if (window == nullptr)
    {
        return 0;
    }

    // Image Inversion
    if (glfwGetKey(window, GLFW_KEY_1) == GLFW_PRESS)
    {
        return 1;
    }

    // Grayscale
    if (glfwGetKey(window, GLFW_KEY_2) == GLFW_PRESS)
    {
        return 2;
    }

    // Box Blur
    if (glfwGetKey(window, GLFW_KEY_3) == GLFW_PRESS)
    {
        return 3;
    }

    // No filter selection key pressed
    return 0;
}

// ========================================================================================================
// Blur radius control: '[' decreases, ']' increases
// ============================================================

int OpenGLRenderer::getBlurRadiusChange()
{
    if (window == nullptr)
    {
        return 0;
    }

    int change = 0;

    bool leftNow  = (glfwGetKey(window, GLFW_KEY_LEFT_BRACKET)  == GLFW_PRESS);
    bool rightNow = (glfwGetKey(window, GLFW_KEY_RIGHT_BRACKET) == GLFW_PRESS);

    // Act only when the key was just pressed (not while held down)
    if (leftNow && !leftBracketWasPressed)
    {
        change = -1;
    }

    if (rightNow && !rightBracketWasPressed)
    {
        change = 1;
    }

    // Remember the state for the next frame
    leftBracketWasPressed  = leftNow;
    rightBracketWasPressed = rightNow;

    return change;
}


//================================== keyboard input processing ===========================================


void OpenGLRenderer::processInput()
{
    // =====================================
    // Translation
    // =====================================

    if (glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS)
    {
        positionY += 0.05f;
    }

    if (glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS)
    {
        positionY -= 0.05f;
    }

    if (glfwGetKey(window, GLFW_KEY_LEFT) == GLFW_PRESS)
    {
        positionX -= 0.05f;
    }

    if (glfwGetKey(window, GLFW_KEY_RIGHT) == GLFW_PRESS)
    {
        positionX += 0.05f;
    }


    // =====================================
    // Rotation around X-axis
    // =====================================

    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS)
    {
        rotationX += 0.5f;
    }

    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS)
    {
        rotationX -= 0.5f;
    }


    // =====================================
    // Rotation around Y-axis
    // =====================================

    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS)
    {
        rotationY -= 0.5f;
    }

    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS)
    {
        rotationY += 0.5f;
    }


    // =====================================
    // Rotation around Z-axis
    // =====================================

    if (glfwGetKey(window, GLFW_KEY_X) == GLFW_PRESS)
    {
        rotationZ -= 0.5f;
    }

    if (glfwGetKey(window, GLFW_KEY_Z) == GLFW_PRESS)
    {
        rotationZ += 0.5f;
    }


    // =====================================
    // Zoom
    // =====================================

    if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS)
    {
        fov -= 1.0f;
    }

    if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS)
    {
        fov += 1.0f;
    }


    // ==================================
    // Reset
    // ==================================

    if (glfwGetKey(window, GLFW_KEY_R) == GLFW_PRESS)
    {
    	positionX = 0.0f;
    	positionY = 0.0f;
    	positionZ = 0.0f;

    	rotationX = 0.0f;
    	rotationY = 0.0f;
    	rotationZ = 0.0f;

    	fov = 45.0f;
    }

}

//================================ HUD CREATION ==================================

bool OpenGLRenderer::createHud(int hudWidth, int hudHeight)
{
    this->hudWidth = hudWidth;
    this->hudHeight = hudHeight;

    // ----- HUD texture -----
    glGenTextures(1, &hudTexture);
    glBindTexture(GL_TEXTURE_2D, hudTexture);

    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);

    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8,
                 hudWidth, hudHeight, 0,
                 GL_RGB, GL_UNSIGNED_BYTE, nullptr);

    glBindTexture(GL_TEXTURE_2D, 0);

    // ----- HUD quad (top-left corner of the window) -----
    // Coordinates are screen coordinates from -1 to +1
    float margin = 0.03f;

    float left   = -1.0f + margin;
    float top    =  1.0f - margin;
    float right  = left + 2.0f * hudWidth  / width;
    float bottom = top  - 2.0f * hudHeight / height;

    float vertices[] =
    {
        // Position            // Texture coordinates
        left,  bottom, 0.0f,   0.0f, 1.0f,
        right, bottom, 0.0f,   1.0f, 1.0f,
        left,  top,    0.0f,   0.0f, 0.0f,
        right, top,    0.0f,   1.0f, 0.0f
    };

    glGenVertexArrays(1, &hudVAO);
    glBindVertexArray(hudVAO);

    glGenBuffers(1, &hudVBO);
    glBindBuffer(GL_ARRAY_BUFFER, hudVBO);
    glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);

    // Position attribute
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE,
                          5 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);

    // Texture coordinate attribute
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE,
                          5 * sizeof(float), (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(1);

    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindVertexArray(0);

    cout << "HUD overlay created successfully!" << endl;

    return true;
}

//================================ HUD UPDATE ==================================

void OpenGLRenderer::updateHud(const unsigned char* bgrData)
{
    if (hudTexture == 0 || bgrData == nullptr)
    {
        return;
    }

    makeContextCurrent();

    glBindTexture(GL_TEXTURE_2D, hudTexture);

    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);

    // OpenCV images are BGR, so GL_BGR is used here
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0,
                    hudWidth, hudHeight,
                    GL_BGR, GL_UNSIGNED_BYTE, bgrData);

    glBindTexture(GL_TEXTURE_2D, 0);
}

//================================ HUD DRAWING ==================================

void OpenGLRenderer::drawHud()
{
    // Identity matrix = no 3D transform, so the HUD stays fixed on screen
    glm::mat4 identity = glm::mat4(1.0f);

    glUniformMatrix4fv(mvpLocation, 1, GL_FALSE, glm::value_ptr(identity));

    // Depth test off, so the HUD is always drawn on top of the video
    glDisable(GL_DEPTH_TEST);

    glBindTexture(GL_TEXTURE_2D, hudTexture);
    glBindVertexArray(hudVAO);

    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

    glEnable(GL_DEPTH_TEST);
}

//================================ OPENGL RENDERING ==================================

void OpenGLRenderer::render()
{
    // Make OpenGL context current
    makeContextCurrent();

    // 2. Process keyboard input
    processInput();


    // 3. Configure viewport
    int framebufferWidth;
    int framebufferHeight;

    glfwGetFramebufferSize(
        window,
        &framebufferWidth,
        &framebufferHeight
    );

    if (framebufferWidth == 0 || framebufferHeight == 0)
    {
        return;
    }

    glViewport(
        0,
        0,
        framebufferWidth,
        framebufferHeight
    );


    // 4. Clear color and depth buffers
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);

    glClear(
        GL_COLOR_BUFFER_BIT |
        GL_DEPTH_BUFFER_BIT
    );


    // 5. MODEL MATRIX ===========================
    glm::mat4 model = glm::mat4(1.0f);

    // Translate the mesh
    model = glm::translate(
        model,
        glm::vec3(positionX, positionY, positionZ)
    );

    // Rotate around X-axis
    model = glm::rotate(
        model,
        glm::radians(rotationX),
        glm::vec3(1.0f, 0.0f, 0.0f)
    );

    // Rotate around Y-axis
    model = glm::rotate(
        model,
        glm::radians(rotationY),
        glm::vec3(0.0f, 1.0f, 0.0f)
    );

    // Rotate around Z-axis
    model = glm::rotate(
        model,
        glm::radians(rotationZ),
        glm::vec3(0.0f, 0.0f, 1.0f)
    );


    // 6. VIEW MATRIX ========================
    glm::mat4 view = glm::lookAt(

        // Camera position
        glm::vec3(0.0f, 0.0f, 3.0f),

        // Camera looking towards origin
        glm::vec3(0.0f, 0.0f, 0.0f),

        // Camera up direction
        glm::vec3(0.0f, 1.0f, 0.0f)
    );


    // 7. PROJECTION MATRIX ===================
    glm::mat4 projection = glm::perspective(

        // Field of view
        glm::radians(fov),

        // Framebuffer aspect ratio
        static_cast<float>(framebufferWidth) /
        framebufferHeight,

        // Near clipping plane
        0.1f,

        // Far clipping plane
        100.0f
    );


    // =====================================
    // 8. COMBINE MVP MATRICES
    // =====================================

    glm::mat4 mvp = projection * view * model;


    // =====================================
    // 9. Activate shader program
    // =====================================

    glUseProgram(shaderProgram);


    // Send MVP matrix to vertex shader
    glUniformMatrix4fv(
        mvpLocation,
        1,
        GL_FALSE,
        glm::value_ptr(mvp)
    );


    // =====================================
    // 10. Bind texture
    // =====================================

    glActiveTexture(GL_TEXTURE0);

    glBindTexture(
        GL_TEXTURE_2D,
        texture
    );

    glUniform1i(
        textureLocation,
        0
    );

    // Select grayscale or RGB rendering
    glUniform1i(
        grayLocation,
        (channels == 1) ? 1 : 0
    );


    // =====================================
    // 11. Render 3D textured mesh
    // =====================================

    glBindVertexArray(VAO);


    glDrawElements(
    	GL_TRIANGLES,
    	36,
    	GL_UNSIGNED_INT,
    	(void*)0
    );

    // =====================================
    // Draw HUD overlay on top of the video
    // =====================================

    if (hudTexture != 0)
    {
        drawHud();
    }


    // =====================================
    // 12. Unbind resources
    // =====================================

    glBindVertexArray(0);

    glBindTexture(GL_TEXTURE_2D, 0);

    glUseProgram(0);


    // =====================================
    // 13. Display rendered output
    // =====================================

    glfwSwapBuffers(window);
}

//=========================================================================================

// Check window status
bool OpenGLRenderer::shouldClose()
{
    return (window == nullptr ||
            glfwWindowShouldClose(window));
}


// Process window events
void OpenGLRenderer::pollEvents()
{
    glfwPollEvents();
}

// Make OpenGL context current
void OpenGLRenderer::makeContextCurrent()
{
    if (window != nullptr)
    {
        glfwMakeContextCurrent(window);
    }
}

// Release OpenGL resources
void OpenGLRenderer::cleanup()
{
    if (window != nullptr)
    {
        makeContextCurrent();

        // Delete texture
        if (texture != 0)
        {
            glDeleteTextures(1, &texture);
            texture = 0;
        }

        // Delete VBO
        if (VBO != 0)
        {
            glDeleteBuffers(1, &VBO);
            VBO = 0;
        }

        // Delete VAO
        if (VAO != 0)
        {
            glDeleteVertexArrays(1, &VAO);
            VAO = 0;
        }

	// Delete EBO
	if (EBO != 0)
	{
    		glDeleteBuffers(1, &EBO);
    		EBO = 0;
	}
       
	// Delete HUD resources
        if (hudTexture != 0)
        {
            glDeleteTextures(1, &hudTexture);
            hudTexture = 0;
        }

        if (hudVBO != 0)
        {
            glDeleteBuffers(1, &hudVBO);
            hudVBO = 0;
        }

        if (hudVAO != 0)
        {
            glDeleteVertexArrays(1, &hudVAO);
            hudVAO = 0;
        }

         // Delete shader program
        if (shaderProgram != 0)
        {
            glDeleteProgram(shaderProgram);
            shaderProgram = 0;
        }
        
        // Destroy window
        glfwDestroyWindow(window);
        window = nullptr;
    }

    if (glfwInitialized)
    {
        glfwTerminate();
        glfwInitialized = false;
    }

    cout << "OpenGL resources released!" << endl;
}

int OpenGLRenderer::getResolutionSelection()
{
    int key = 0;

    if (glfwGetKey(window, GLFW_KEY_4) == GLFW_PRESS)
        key = 1;

    else if (glfwGetKey(window, GLFW_KEY_5) == GLFW_PRESS)
        key = 2;

    else if (glfwGetKey(window, GLFW_KEY_6) == GLFW_PRESS)
        key = 3;

    int result = (key != previousResolutionKey) ? key : 0;

    previousResolutionKey = key;

    return result;
}


bool OpenGLRenderer::resizeTexture(int newWidth, int newHeight)
{
    makeContextCurrent();

    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

    glBindTexture(GL_TEXTURE_2D, texture);

    glTexImage2D(
        GL_TEXTURE_2D, 0, GL_RGB8,
        newWidth, newHeight, 0,
        GL_BGR, GL_UNSIGNED_BYTE, nullptr
    );

    glBindTexture(GL_TEXTURE_2D, 0);

    if (glGetError() != GL_NO_ERROR)
        return false;

    width = newWidth;
    height = newHeight;

    return true;
}


// Destructor
OpenGLRenderer::~OpenGLRenderer()
{
    cleanup();
}
