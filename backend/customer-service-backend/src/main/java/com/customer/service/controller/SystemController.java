package com.customer.service.controller;

import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RestController;

import java.util.LinkedHashMap;
import java.util.Map;

@RestController
public class SystemController {

    @GetMapping("/api/system/health")
    public Map<String, Object> health() {

        Map<String, Object> result = new LinkedHashMap<>();

        result.put("code", 200);
        result.put("service", "Java Backend");
        result.put("status", "UP");
        result.put("message", "Spring Boot 服务运行正常");

        return result;
    }
}
