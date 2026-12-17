#include "../ds4.c"
#include <assert.h>

int main(void) {
    ds4_vocab v;
    memset(&v, 0, sizeof(v));
    v.bos_id = v.eos_id = v.sop_id = v.system_id = v.user_id = v.assistant_id = -1;
    v.observation_id = v.think_start_id = v.think_end_id = -1;
    v.tool_call_start_id = v.tool_call_end_id = -1;
    v.tool_response_start_id = v.tool_response_end_id = -1;
    v.arg_key_start_id = v.arg_key_end_id = -1;
    v.arg_value_start_id = v.arg_value_end_id = -1;
    v.dsml_id = v.im_start_id = v.im_end_id = v.endoftext_id = -1;
    v.ref_start_id = 1001;
    v.ref_end_id = 1002;
    v.box_start_id = 1003;
    v.box_end_id = 1004;
    v.point_start_id = 1005;
    v.point_end_id = 1006;
    v.polygon_start_id = 1007;
    v.polygon_end_id = 1008;

    const struct {
        const char *text;
        int id;
    } cases[] = {
        {"<｜ref｜>button", 1001},
        {"<｜/ref｜> ", 1002},
        {"<｜box｜>[0,0,10,10]", 1003},
        {"<｜/box｜>", 1004},
        {"<｜point｜>[5,5]", 1005},
        {"<｜/point｜>", 1006},
        {"<｜polygon｜>[0,0]", 1007},
        {"<｜/polygon｜>", 1008},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        int tok = -1;
        size_t len = 0;
        assert(special_token_at(&v, cases[i].text, &tok, &len));
        assert(tok == cases[i].id);
        assert(len > 0);
    }

    v.box_start_id = -1;
    int tok = -1;
    size_t len = 0;
    assert(!special_token_at(&v, "<｜box｜>", &tok, &len));
    puts("V4.1 grounding special tokens: PASS");
    return 0;
}
