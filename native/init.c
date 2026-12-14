/* Minimal disposable guest init. Not linked to the experimental leaf.
   The ordinary guest supervisor drops privileges before all measurements. */
#define _GNU_SOURCE
#include <sys/mount.h>
#include <sys/prctl.h>
#include <sys/reboot.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <sys/sysinfo.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <grp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <cpuid.h>

#define CHECK(test) do { if (!(test)) { perror(#test); _exit(99); } } while (0)

static void check_guest(void) {
    struct sysinfo s;
    struct rlimit limit;
    unsigned a,b,c,d;
    CHECK(getuid()==65534 && getgid()==65534 && getgroups(0,NULL)==0);
    CHECK(prctl(PR_GET_NO_NEW_PRIVS,0,0,0,0)==1);
    CHECK(!getrlimit(RLIMIT_CPU,&limit) && limit.rlim_max==10);
    CHECK(!sysinfo(&s) && s.totalram*(unsigned long long)s.mem_unit<=(384u<<20));
    CHECK(sysconf(_SC_NPROCESSORS_ONLN)==1);
    CHECK(__get_cpuid(1,&a,&b,&c,&d) && (d&bit_SSE2));
    printf("CPU logical=1 SSE2=1 AVX=%d FMA=%d memory=%llu uid=%d gid=%d nnp=1 cpu_limit=10\n",
           !!(c&bit_AVX),!!(c&bit_FMA),s.totalram*(unsigned long long)s.mem_unit,getuid(),getgid());
    char line[2048];
    FILE *f=fopen("/proc/sys/kernel/random/boot_id","r");
    CHECK(f && fgets(line,sizeof(line),f));
    printf("BOOT %s",line);
    fclose(f);
    f=fopen("/proc/net/dev","r");
    CHECK(f);
    int net=0;
    while(fgets(line,sizeof(line),f)) {
        if(strchr(line,':')) {
            char name[64];
            CHECK(sscanf(line," %63[^:]",name)==1 && !strcmp(name,"lo"));
            net++;
        }
    }
    CHECK(net==1);
    fclose(f);
    f=fopen("/proc/self/mounts","r");
    CHECK(f);
    int proc=0;
    while(fgets(line,sizeof(line),f)) {
        char source[128],path[128],type[64],opts[512];
        CHECK(sscanf(line,"%127s %127s %63s %511s",source,path,type,opts)==4);
        printf("MOUNT %s %s %s %s\n",source,path,type,opts);
        if(!strcmp(path,"/proc")) {
            CHECK(!strcmp(type,"proc") && !strncmp(opts,"ro",2));
            proc++;
        } else {
            CHECK(!strcmp(path,"/") && (!strcmp(type,"rootfs") || !strcmp(type,"tmpfs") ||
                                        !strcmp(type,"ramfs")));
        }
    }
    fclose(f);
    CHECK(proc==1);
    f=fopen("/proc/self/status","r");
    CHECK(f);
    unsigned long long caps=1;
    while(fgets(line,sizeof(line),f)) if(!strncmp(line,"CapEff:",7))
        CHECK(sscanf(line+7,"%llx",&caps)==1);
    fclose(f);
    CHECK(!caps);
    CHECK(access("/vectors",R_OK)==0 && access("/vectors",W_OK)!=0);
    CHECK(access("/vectors",X_OK)!=0 && access("/init",W_OK)!=0);
    CHECK(access("/trial",W_OK)!=0 && access("/trial",X_OK)==0);
    puts("ISOLATION PASS network=loopback-only mounts=guest-only capabilities=0 fixtures=read-only");
    fflush(stdout);
}

int main(void) {
    /* Refuse invocation outside the guest boot context. */
    if(getpid()!=1 || getuid()!=0) return 91;
    if (mount("devtmpfs","/dev","devtmpfs",MS_NOSUID|MS_NOEXEC,NULL)==0) {
        int fd=open("/dev/console",O_RDWR);
        if(fd<0) return 92;
        for(int i=0;i<3;i++) if(dup2(fd,i)<0) return 92;
        if(fd>2) close(fd);
        if(umount2("/dev",MNT_DETACH)) return 92;
    }
    setvbuf(stdout,NULL,_IONBF,0);
    CHECK(!mount("proc","/proc","proc",MS_RDONLY|MS_NOSUID|MS_NODEV|MS_NOEXEC,NULL));
    pid_t pid=fork();
    CHECK(pid>=0);
    if(!pid) {
        CHECK(!setrlimit(RLIMIT_CPU,&(struct rlimit){10,10}));
        CHECK(!setrlimit(RLIMIT_AS,&(struct rlimit){64u<<20,64u<<20}));
        CHECK(!setrlimit(RLIMIT_CORE,&(struct rlimit){0,0}));
        CHECK(!setrlimit(RLIMIT_FSIZE,&(struct rlimit){0,0}));
        CHECK(!setgroups(0,NULL) && !setgid(65534) && !setuid(65534));
        CHECK(!prctl(PR_SET_NO_NEW_PRIVS,1,0,0,0));
        check_guest();
        char *args[]={"/trial",NULL},*env[]={NULL};
        execve(args[0],args,env);
        _exit(98);
    }
    int status;
    CHECK(waitpid(pid,&status,0)==pid);
    printf("GUEST_EXIT %d\n",status);
    reboot(RB_POWER_OFF);
    return 0;
}
