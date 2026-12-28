#include "paradox_tap.h"
#include <cassert>
#include <cstring>

using pdx::server::ClientTag;
using pdx::server::client_name;
using pdx::server::infer_client_tag;

int main() {
    assert(std::strcmp(client_name(ClientTag::Pdxh), "pdxh") == 0);
    assert(infer_client_tag("pdxh", "") == ClientTag::Pdxh);
    assert(infer_client_tag("PDXH", "") == ClientTag::Pdxh);
    assert(infer_client_tag("Pdxh", "openai-python/1.0") == ClientTag::Pdxh);
    assert(infer_client_tag("paradox-harness", "") == ClientTag::Pdxh);
    assert(infer_client_tag("PARADOX-HARNESS", "") == ClientTag::Pdxh);
    assert(infer_client_tag("", "pdxh/0.1.0") == ClientTag::Pdxh);
    assert(infer_client_tag("", "openai-sdk/1.0 pdxh/0.1") == ClientTag::Pdxh);
    assert(infer_client_tag("", "paradox-harness/0.1") == ClientTag::Pdxh);
    // Substring-safety checks
    assert(infer_client_tag("apdxh", "") == ClientTag::Http);
    assert(infer_client_tag("pdxh2", "") == ClientTag::Http);
    assert(infer_client_tag("", "my-pdxh/1.0") == ClientTag::Http);
    assert(infer_client_tag("", "api/1.0") == ClientTag::Http);
    assert(infer_client_tag("", "rapid/2.0") == ClientTag::Http);
    // Existing tags unchanged
    assert(infer_client_tag("pi", "") == ClientTag::Pi);
    assert(infer_client_tag("CODEX", "") == ClientTag::Codex);
    assert(infer_client_tag("", "hermes-agent/1.0") == ClientTag::Hermes);
    assert(infer_client_tag("", "openai-python/1.0") == ClientTag::OpenAiSdk);
    return 0;
}
