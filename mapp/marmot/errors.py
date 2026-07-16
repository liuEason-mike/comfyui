def errors():
    return {
        100000: {"status_code": 500, "description": "未定义错误", "field": ""},
        100001: {"status_code": 400, "description": "数据格式不正确", "field": ""},
        100002: {"status_code": 403, "description": "资源不能操作", "field": ""},
        100003: {"status_code": 409, "description": "资源已存在", "field": ""},
        100004: {"status_code": 404, "description": "主体资源不存在", "field": ""},
        100005: {"status_code": 404, "description": "路由不存在", "field": ""},
        100006: {"status_code": 405, "description": "方法不支持", "field": ""},
        100007: {"status_code": 500, "description": "数据库错误", "field": ""},
        100008: {"status_code": 500, "description": "缓存错误", "field": ""},
        100009: {"status_code": 400, "description": "数据结构不正确", "field": ""},
    }
