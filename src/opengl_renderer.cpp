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

bool OpenGLRenderer::createQuad()
{
    // Position and texture coordinates
    float vertices[] =
    {
        // Position        // Texture coordinates
        -1.0f, -1.0f,      0.0f, 1.0f,

         1.0f, -1.0f,      1.0f, 1.0f,

        -1.0f,  1.0f,      0.0f, 0.0f,

         1.0f,  1.0f,      1.0f, 0.0f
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

    // Position attribute
    glVertexAttribPointer(
        0,
        2,
        GL_FLOAT,
        GL_FALSE,
        4 * sizeof(float),
        (void*)0
    );

    glEnableVertexAttribArray(0);

    // Texture coordinate attribute
    glVertexAttribPointer(
        1,
        2,
        GL_FLOAT,
        GL_FALSE,
        4 * sizeof(float),
        (void*)(2 * sizeof(float))
    );

    glEnableVertexAttribArray(1);

    // Unbind VBO and VAO
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    glBindVertexArray(0);

    cout << "VAO and VBO created successfully!" << endl;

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

        layout(location = 0) in vec2 aPosition;

        layout(location = 1) in vec2 aTexCoord;

        out vec2 TexCoord;

        void main()
        {
            gl_Position = vec4(aPosition, 0.0, 1.0);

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

    // Set texture unit 0
    glUseProgram(shaderProgram);
    
    glUniform1i(textureLocation, 0);

    glUseProgram(0);


    cout << "Shaders compiled and linked successfully!" << endl;

    return true;
}

//================================ OPENGL RENDERING ==================================

void OpenGLRenderer::render()
{
    // Make OpenGL context current
    makeContextCurrent();

    // Set viewport
    glViewport(
        0,
        0,
        width,
        height
    );

    // Clear the screen
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);

    glClear(GL_COLOR_BUFFER_BIT);

    // Activate shader program
    glUseProgram(shaderProgram);

    // Activate texture unit 0
    glActiveTexture(GL_TEXTURE0);

    // Bind texture
    glBindTexture(
        GL_TEXTURE_2D,
        texture
    );

    // Tell shader to use texture unit 0
    glUniform1i(
        textureLocation,
        0
    );

    // Select grayscale or RGB display
    glUniform1i(
        grayLocation,
        (channels == 1) ? 1 : 0
    );

    // Bind VAO
    glBindVertexArray(VAO);

    // Draw rectangle
    glDrawArrays(
        GL_TRIANGLE_STRIP,
        0,
        4
    );

    // Unbind resources
    glBindVertexArray(0);

    glBindTexture(GL_TEXTURE_2D, 0);

    glUseProgram(0);

    // Swap front and back buffers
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

// Destructor

OpenGLRenderer::~OpenGLRenderer()
{
    cleanup();
}
