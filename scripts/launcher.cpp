#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>
#include <string>

int WINAPI WinMain(HINSTANCE hInstance, HINSTANCE hPrevInstance, LPSTR lpCmdLine, int nCmdShow) {
    // Get directory where Madad.exe is located
    char exePath[MAX_PATH];
    GetModuleFileNameA(NULL, exePath, MAX_PATH);
    std::string pathStr(exePath);
    size_t lastSlash = pathStr.find_last_of("\\/");
    std::string dir = (lastSlash != std::string::npos) ? pathStr.substr(0, lastSlash) : ".";

    // Set current working directory to app directory
    SetCurrentDirectoryA(dir.c_str());

    // Prepare CreateProcess to run cmd.exe /c run.bat silently
    STARTUPINFOA si;
    PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof(si));
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE; // completely invisible console

    ZeroMemory(&pi, sizeof(pi));

    char cmdLine[] = "cmd.exe /c run.bat";
    BOOL success = CreateProcessA(
        NULL,
        cmdLine,
        NULL,
        NULL,
        FALSE,
        CREATE_NO_WINDOW,
        NULL,
        dir.c_str(),
        &si,
        &pi
    );

    if (success) {
        CloseHandle(pi.hProcess);
        CloseHandle(pi.hThread);
    } else {
        MessageBoxA(NULL, "Failed to launch Madad via run.bat. Please ensure run.bat exists in the application directory.", "Madad Launcher Error", MB_ICONERROR | MB_OK);
        return 1;
    }

    return 0;
}
