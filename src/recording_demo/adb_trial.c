// Temporary RT-Smart adapter for the existing parent_control.txt controller.
// Only stage in tmpfs while the default vision is stopped.
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#define DIR "/sharefs/srtp_clean/demo_last640_20261124/"
#if defined(TRIAL_800)
#define MHZ "800"
#else
#define MHZ "400"
#endif
int main(int argc,char **argv) {
    if(argc!=3 || strcmp(argv[1],DIR "single_owner_vision.elf") || strcmp(argv[2],"control"))
        return 2;
    int log=open(DIR "qa" MHZ ".log",O_CREAT|O_WRONLY|O_EXCL,0644);
    if(log<0) return 3;
    if(dup2(log,STDOUT_FILENO)<0 || dup2(log,STDERR_FILENO)<0) return 4;
    if(log>2) close(log);
    setvbuf(stdout,NULL,_IONBF,0);
    puts("ADB_TRIAL_BEGIN");
    pid_t pid=fork();
    if(pid==0) {
        char *const args[]={DIR "qa_session.elf",DIR "qa_vision.elf","control",MHZ,"60",NULL};
        execv(args[0],args);
        perror("qa_session");
        _exit(127);
    }
    if(pid<0) return 5;
    int status=0;
    pid_t got;
    do { got=waitpid(pid,&status,0); } while(got<0 && errno==EINTR);
    printf("ADB_TRIAL_DONE waited=%ld status=%d\n",(long)got,status);
    // Keep the parent's pipe alive until the normal off command arrives.
    char c;
    for(;;) {
        ssize_t n=read(STDIN_FILENO,&c,1);
        if(n<0 && errno==EINTR) continue;
        if(n<=0 || c=='q') break;
    }
    puts("ADB_TRIAL_OFF");
    return got==pid && status==0 ? 0 : 6;
}
