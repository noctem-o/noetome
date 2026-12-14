#include <stdio.h>
#include <unistd.h>
int main(void) {
    if(getuid()!=65534 || access("/vectors",W_OK)==0) return 1;
    puts("PREFLIGHT PASS");
    return 0;
}
