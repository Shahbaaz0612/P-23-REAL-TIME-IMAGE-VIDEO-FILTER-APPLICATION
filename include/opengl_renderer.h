#ifndef OPENGL_RENDERER_H
#define OPENGL_RENDERER_H

#include <GL/glew.h>
#include <GLFW/glfw3.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

class OpenGLRenderer
{
public:

    // Initialize OpenGL window and context
    bool initialize(int width, int height, int channels);

    // Make OpenGL context current
    void makeContextCurrent();

	// Creat texture
    bool createTexture();

    // Update texture using PBO
    bool updateTextureFromPBO(GLuint pbo);

	//creat VAO and VBO
	bool createCube();
	
	bool createShaderProgram();

    // Render texture
	 void render();

    // Check window status
    bool shouldClose();

    // Release resources
    void cleanup();

    // Process window events
	void pollEvents();

	// Runtime filter selection
	int getFilterSelection() const;

	// Blur radius key control:
	int getBlurRadiusChange();

	int getResolutionSelection();

	bool resizeTexture(int newWidth, int newHeight);

	// HUD overlay
	bool createHud(int hudWidth, int hudHeight);
	void updateHud(const unsigned char* bgrData);
    
	// Destructor
	~OpenGLRenderer();


private:

    int width = 0;
    int height = 0;
    int channels = 0;

    // GLFW window
    GLFWwindow* window = nullptr;

    // OpenGL texture
    GLuint texture = 0;

    bool glfwInitialized = false;
    
	// VAO, VBO, EBO
    GLuint VAO = 0;
    GLuint VBO = 0;
    GLuint EBO = 0;

	// Shader program
    GLuint shaderProgram = 0;

	// Shader uniform locations
    GLint textureLocation = -1;
    GLint grayLocation = -1;

    // MVP uniform location
GLint mvpLocation = -1;

// Translation
float positionX = 0.0f;
float positionY = 0.0f;
float positionZ = 0.0f;

// Rotation angles in degrees
float rotationX = 0.0f;
float rotationY = 0.0f;
float rotationZ = 0.0f;

// Perspective field of view
float fov = 45.0f;


    // HUD overlay resources
    GLuint hudTexture = 0;
    GLuint hudVAO = 0;
    GLuint hudVBO = 0;
    int hudWidth = 0;
    int hudHeight = 0;

    // Draw the HUD quad (called from render)
    void drawHud();


// Keyboard input processing
void processInput();

// Previous state of '[' and ']' keys
    bool leftBracketWasPressed = false;
    bool rightBracketWasPressed = false;

    int previousResolutionKey = 0;
    
};

#endif
