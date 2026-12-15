.section .rodata
.global encoder_math_begin, encoder_math_end
encoder_math_begin:
    .incbin "csrc/runtime/encoder_math.z"
encoder_math_end:
.section .note.GNU-stack,"",@progbits
