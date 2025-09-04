// Package openai provides request translation functionality for OpenAI to Gemini CLI API compatibility.
// It converts OpenAI Chat Completions requests into Gemini CLI compatible JSON using gjson/sjson only.
package chat_completions

import (
    "bytes"
    "encoding/json"
    "fmt"
    "strings"

    "github.com/luispater/CLIProxyAPI/internal/misc"
    log "github.com/sirupsen/logrus"
    "github.com/tidwall/gjson"
    "github.com/tidwall/sjson"
)

// ConvertOpenAIRequestToGeminiCLI converts an OpenAI Chat Completions request (raw JSON)
// into a complete Gemini CLI request JSON. All JSON construction uses sjson and lookups use gjson.
//
// Parameters:
//   - modelName: The name of the model to use for the request
//   - rawJSON: The raw JSON request data from the OpenAI API
//   - stream: A boolean indicating if the request is for a streaming response (unused in current implementation)
//
// Returns:
//   - []byte: The transformed request data in Gemini CLI API format
func ConvertOpenAIRequestToGeminiCLI(modelName string, inputRawJSON []byte, _ bool) []byte {
	rawJSON := bytes.Clone(inputRawJSON)
	// Base envelope
	out := []byte(`{"project":"","request":{"contents":[],"generationConfig":{"thinkingConfig":{"include_thoughts":true}}},"model":"gemini-2.5-pro"}`)

	// Model
	out, _ = sjson.SetBytes(out, "model", modelName)

	// Reasoning effort -> thinkingBudget/include_thoughts
	re := gjson.GetBytes(rawJSON, "reasoning_effort")
	if re.Exists() {
		switch re.String() {
		case "none":
			out, _ = sjson.DeleteBytes(out, "request.generationConfig.thinkingConfig.include_thoughts")
			out, _ = sjson.SetBytes(out, "request.generationConfig.thinkingConfig.thinkingBudget", 0)
		case "auto":
			out, _ = sjson.SetBytes(out, "request.generationConfig.thinkingConfig.thinkingBudget", -1)
		case "low":
			out, _ = sjson.SetBytes(out, "request.generationConfig.thinkingConfig.thinkingBudget", 1024)
		case "medium":
			out, _ = sjson.SetBytes(out, "request.generationConfig.thinkingConfig.thinkingBudget", 8192)
		case "high":
			out, _ = sjson.SetBytes(out, "request.generationConfig.thinkingConfig.thinkingBudget", 24576)
		default:
			out, _ = sjson.SetBytes(out, "request.generationConfig.thinkingConfig.thinkingBudget", -1)
		}
	} else {
		out, _ = sjson.SetBytes(out, "request.generationConfig.thinkingConfig.thinkingBudget", -1)
	}

	// Temperature/top_p/top_k
	if tr := gjson.GetBytes(rawJSON, "temperature"); tr.Exists() && tr.Type == gjson.Number {
		out, _ = sjson.SetBytes(out, "request.generationConfig.temperature", tr.Num)
	}
	if tpr := gjson.GetBytes(rawJSON, "top_p"); tpr.Exists() && tpr.Type == gjson.Number {
		out, _ = sjson.SetBytes(out, "request.generationConfig.topP", tpr.Num)
	}
	if tkr := gjson.GetBytes(rawJSON, "top_k"); tkr.Exists() && tkr.Type == gjson.Number {
		out, _ = sjson.SetBytes(out, "request.generationConfig.topK", tkr.Num)
	}

	// messages -> systemInstruction + contents
	messages := gjson.GetBytes(rawJSON, "messages")
	if messages.IsArray() {
		arr := messages.Array()
		// First pass: assistant tool_calls id->name map
		tcID2Name := map[string]string{}
		for i := 0; i < len(arr); i++ {
			m := arr[i]
			if m.Get("role").String() == "assistant" {
				tcs := m.Get("tool_calls")
				if tcs.IsArray() {
					for _, tc := range tcs.Array() {
						if tc.Get("type").String() == "function" {
							id := tc.Get("id").String()
							name := tc.Get("function.name").String()
							if id != "" && name != "" {
								tcID2Name[id] = name
							}
						}
					}
				}
			}
		}

        // Second pass build systemInstruction/tool responses cache
        toolResponses := map[string]string{} // tool_call_id -> response text
        for i := 0; i < len(arr); i++ {
            m := arr[i]
            role := m.Get("role").String()
            if role == "tool" {
                toolCallID := m.Get("tool_call_id").String()
                if toolCallID != "" {
                    c := m.Get("content")
                    if c.Type == gjson.String {
                        toolResponses[toolCallID] = c.String()
                    } else if c.IsObject() && c.Get("type").String() == "text" {
                        toolResponses[toolCallID] = c.Get("text").String()
                    } else if c.IsArray() {
                        // Accept array-form tool content: collect all text parts; fallback to JSON fragments if present
                        parts := c.Array()
                        acc := ""
                        for _, it := range parts {
                            if it.IsObject() {
                                t := it.Get("type").String()
                                if t == "text" && it.Get("text").Exists() {
                                    acc += it.Get("text").String()
                                    continue
                                }
                                // Handle {type:"json", json:{...}} shape
                                if it.Get("json").Exists() {
                                    acc += it.Get("json").Raw
                                    continue
                                }
                            }
                            if it.Raw != "" {
                                if acc != "" {
                                    acc += " "
                                }
                                acc += it.Raw
                            }
                        }
                        if acc != "" {
                            toolResponses[toolCallID] = acc
                        }
                    }
                }
            }
        }

		for i := 0; i < len(arr); i++ {
			m := arr[i]
			role := m.Get("role").String()
			content := m.Get("content")

			if role == "system" && len(arr) > 1 {
				// system -> request.systemInstruction as a user message style
				if content.Type == gjson.String {
					out, _ = sjson.SetBytes(out, "request.systemInstruction.role", "user")
					out, _ = sjson.SetBytes(out, "request.systemInstruction.parts.0.text", content.String())
				} else if content.IsObject() && content.Get("type").String() == "text" {
					out, _ = sjson.SetBytes(out, "request.systemInstruction.role", "user")
					out, _ = sjson.SetBytes(out, "request.systemInstruction.parts.0.text", content.Get("text").String())
				}
			} else if role == "user" || (role == "system" && len(arr) == 1) {
				// Build single user content node to avoid splitting into multiple contents
				node := []byte(`{"role":"user","parts":[]}`)
				if content.Type == gjson.String {
					node, _ = sjson.SetBytes(node, "parts.0.text", content.String())
				} else if content.IsArray() {
					items := content.Array()
					p := 0
					for _, item := range items {
						switch item.Get("type").String() {
						case "text":
							node, _ = sjson.SetBytes(node, "parts."+itoa(p)+".text", item.Get("text").String())
							p++
						case "image_url":
							imageURL := item.Get("image_url.url").String()
							if len(imageURL) > 5 {
								pieces := strings.SplitN(imageURL[5:], ";", 2)
								if len(pieces) == 2 && len(pieces[1]) > 7 {
									mime := pieces[0]
									data := pieces[1][7:]
									node, _ = sjson.SetBytes(node, "parts."+itoa(p)+".inlineData.mime_type", mime)
									node, _ = sjson.SetBytes(node, "parts."+itoa(p)+".inlineData.data", data)
									p++
								}
							}
						case "file":
							filename := item.Get("file.filename").String()
							fileData := item.Get("file.file_data").String()
							ext := ""
							if sp := strings.Split(filename, "."); len(sp) > 1 {
								ext = sp[len(sp)-1]
							}
							if mimeType, ok := misc.MimeTypes[ext]; ok {
								node, _ = sjson.SetBytes(node, "parts."+itoa(p)+".inlineData.mime_type", mimeType)
								node, _ = sjson.SetBytes(node, "parts."+itoa(p)+".inlineData.data", fileData)
								p++
							} else {
								log.Warnf("Unknown file name extension '%s' in user message, skip", ext)
							}
						}
					}
				}
				out, _ = sjson.SetRawBytes(out, "request.contents.-1", node)
            } else if role == "assistant" {
                // Prefer handling tool_calls when present, regardless of content being an empty string
                tcs := m.Get("tool_calls")
                if tcs.IsArray() && len(tcs.Array()) > 0 {
                    // Tool calls -> single model content with functionCall parts
                    node := []byte(`{"role":"model","parts":[]}`)
                    p := 0
                    fIDs := make([]string, 0)
                    for _, tc := range tcs.Array() {
                        if tc.Get("type").String() != "function" {
                            continue
                        }
                        fid := tc.Get("id").String()
                        fname := tc.Get("function.name").String()
                        fargs := tc.Get("function.arguments").String()
                        node, _ = sjson.SetBytes(node, "parts."+itoa(p)+".functionCall.name", fname)
                        node, _ = sjson.SetRawBytes(node, "parts."+itoa(p)+".functionCall.args", []byte(fargs))
                        p++
                        if fid != "" {
                            fIDs = append(fIDs, fid)
                        }
                    }
                    out, _ = sjson.SetRawBytes(out, "request.contents.-1", node)

                    // Append a single tool content combining name + response per function
                    toolNode := []byte(`{"role":"tool","parts":[]}`)
                    pp := 0
                    for _, fid := range fIDs {
                        if name, ok := tcID2Name[fid]; ok {
                            toolNode, _ = sjson.SetBytes(toolNode, "parts."+itoa(pp)+".functionResponse.name", name)
                            resp := toolResponses[fid]
                            if resp == "" {
                                resp = "{}"
                            }
                            toolNode, _ = sjson.SetRawBytes(toolNode, "parts."+itoa(pp)+".functionResponse.response", []byte(`{"result":`+quoteIfNeeded(resp)+`}`))
                            pp++
                        }
                    }
                    if pp > 0 {
                        out, _ = sjson.SetRawBytes(out, "request.contents.-1", toolNode)
                    }
                    // If assistant also had non-empty text alongside tool_calls, preserve it as a separate model part
                    if content.Type == gjson.String && strings.TrimSpace(content.String()) != "" {
                        node2 := []byte(`{"role":"model","parts":[{"text":""}]}`)
                        node2, _ = sjson.SetBytes(node2, "parts.0.text", content.String())
                        out, _ = sjson.SetRawBytes(out, "request.contents.-1", node2)
                    }
                } else if content.Type == gjson.String {
                    // Assistant text -> single model content
                    node := []byte(`{"role":"model","parts":[{"text":""}]}`)
                    node, _ = sjson.SetBytes(node, "parts.0.text", content.String())
                    out, _ = sjson.SetRawBytes(out, "request.contents.-1", node)
                }
            }
		}
	}

    // tools -> request.tools[0].functionDeclarations
    // Sanitize JSON Schema: remove unsupported fields like parameters.$schema for Gemini CLI
    tools := gjson.GetBytes(rawJSON, "tools")
    if tools.IsArray() && len(tools.Array()) > 0 {
        out, _ = sjson.SetRawBytes(out, "request.tools", []byte(`[{"functionDeclarations":[]}]`))
        fdPath := "request.tools.0.functionDeclarations"
        for _, t := range tools.Array() {
            if t.Get("type").String() != "function" {
                continue
            }
            fn := t.Get("function")
            if !fn.Exists() || !fn.IsObject() {
                continue
            }
            fnJSON := []byte(fn.Raw)
            fnJSON = sanitizeFunctionDeclaration(fnJSON)
            out, _ = sjson.SetRawBytes(out, fdPath+".-1", fnJSON)
        }
    }

	return out
}

// itoa converts int to string without strconv import for few usages.
func itoa(i int) string { return fmt.Sprintf("%d", i) }

// quoteIfNeeded ensures a string is valid JSON value (quotes plain text), pass-through for JSON objects/arrays.
func quoteIfNeeded(s string) string {
	s = strings.TrimSpace(s)
	if s == "" {
		return "\"\""
	}
	if len(s) > 0 && (s[0] == '{' || s[0] == '[') {
		return s
	}
	// escape quotes minimally
	s = strings.ReplaceAll(s, "\\", "\\\\")
	s = strings.ReplaceAll(s, "\"", "\\\"")
	return "\"" + s + "\""
}

// sanitizeFunctionDeclaration normalizes OpenAI-style function specs to Gemini-compatible declarations.
// - Prefers `parameters` if present, otherwise uses `json_schema.schema`.
// - Removes unsupported JSON Schema keys like $schema, anyOf/oneOf/allOf/not.
// - For combinators (anyOf/oneOf/allOf), falls back to the first variant's simple `type` when possible;
//   otherwise degrades to a permissive string type to keep the schema valid.
func sanitizeFunctionDeclaration(fnJSON []byte) []byte {
    var m map[string]any
    if err := json.Unmarshal(fnJSON, &m); err != nil {
        return fnJSON
    }

    // Helper to sanitize arbitrary schema recursively
    var sanitize func(any) any
    sanitize = func(v any) any {
        switch x := v.(type) {
        case map[string]any:
            // Drop unsupported meta keys
            delete(x, "$schema")
            // Handle combinators by choosing first simple branch
            if anyOf, ok := x["anyOf"].([]any); ok && len(anyOf) > 0 {
                // Try to adopt first branch's simple type
                if br, ok2 := anyOf[0].(map[string]any); ok2 {
                    if t, ok3 := br["type"]; ok3 {
                        x["type"] = t
                    }
                }
                delete(x, "anyOf")
            }
            if oneOf, ok := x["oneOf"].([]any); ok && len(oneOf) > 0 {
                if br, ok2 := oneOf[0].(map[string]any); ok2 {
                    if t, ok3 := br["type"]; ok3 {
                        x["type"] = t
                    }
                }
                delete(x, "oneOf")
            }
            if allOf, ok := x["allOf"].([]any); ok && len(allOf) > 0 {
                // Keep the first branch heuristically
                if br, ok2 := allOf[0].(map[string]any); ok2 {
                    for k, v2 := range br {
                        if k == "$schema" || k == "anyOf" || k == "oneOf" || k == "allOf" || k == "not" {
                            continue
                        }
                        x[k] = v2
                    }
                }
                delete(x, "allOf")
            }
            delete(x, "not")

            // Normalize array of types like ["string","null"] -> "string"
            if ta, ok := x["type"].([]any); ok && len(ta) > 0 {
                x["type"] = ta[0]
            }

            // Recurse common schema containers
            if props, ok := x["properties"].(map[string]any); ok {
                for k, pv := range props {
                    props[k] = sanitize(pv)
                }
            }
            if items, ok := x["items"].(map[string]any); ok {
                x["items"] = sanitize(items)
            } else if arr, ok := x["items"].([]any); ok {
                for i := range arr {
                    arr[i] = sanitize(arr[i])
                }
                x["items"] = arr
            }

            return x
        case []any:
            for i := range x {
                x[i] = sanitize(x[i])
            }
            return x
        default:
            return v
        }
    }

    // Choose parameters source
    var params any
    if p, ok := m["parameters"]; ok {
        params = p
    } else if js, ok := m["json_schema"].(map[string]any); ok {
        if sch, ok2 := js["schema"]; ok2 {
            params = sch
        }
    }
    if params != nil {
        m["parameters"] = sanitize(params)
        // Clean top-level leftover too
        if pm, ok := m["parameters"].(map[string]any); ok {
            delete(pm, "$schema")
        }
    }

    out, err := json.Marshal(m)
    if err != nil {
        return fnJSON
    }
    return out
}
