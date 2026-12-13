#ifndef PS1V_LOG_H
#define PS1V_LOG_H
// log to ux0:data/ps1v/log.txt (gx.c uses RSTV_LOG)
void ps1v_log(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
#define RSTV_LOG(...) ps1v_log(__VA_ARGS__)
#endif
