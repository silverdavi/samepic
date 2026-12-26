// Just enough for _engine.c to compile without Python.
struct PyModuleDef { int a; const char *b, *c; long d; void *e, *f, *g, *h, *i; };
#define PyModuleDef_HEAD_INIT 0
#define PyMODINIT_FUNC void *
#define PyModule_Create(m) ((void *)(m))
