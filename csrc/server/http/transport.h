#pragma once
#include "server.h"
#include "http_parse.h"
#include <vector>

namespace pdx::server {

inline constexpr size_t kMaxHttpWireBytes = 16u << 20;

int listen_port();
int ready(int fd, short flags, int ms);
void set_active_client(int fd);
bool abort_requested();
bool send_all(int fd, View msg);
bool reply(int fd, const char *status, View body);
Request read_request(int fd, std::vector<char> &buf);

} // namespace pdx::server
