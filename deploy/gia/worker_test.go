package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestFields(t *testing.T) {
	for _, bad := range []string{`{}`, `{"prompt":" "}`, `{"prompt":"x","seed":null}`, `{"prompt":"x","seed":-1}`, `{"prompt":"x","Seed":1}`, `{"prompt":"x","seed":4294967296}`, `{"prompt":"x","out":"foo"}`, `{"prompt":"x","cond":{"path":"/etc/passwd"}}`, `{"prompt":"x","fps":25}`, `{"prompt":"x","width":1920}`, `{"prompt":"x","height":999}`, `{"prompt":"x","frames":8}`, `{"prompt":"x","frames":129}`, `{"prompt":"x","model":"foo"}`, `{"prompt":"x","text_service":"https://other"}`, `{"prompt":"` + strings.Repeat("é", 2049) + `"}`} {
		if _, ok := parse([]byte(bad)); ok {
			t.Fatal("accepted invalid clip")
		}
	}
	j, ok := parse([]byte(`{"prompt":"snow","seed":4294967295}`))
	if !ok || j.Width != 832 || j.Height != 480 || j.Frames != 124 || j.FPS != 24 {
		t.Fatal(j)
	}
}

func send(s *server, token, body string) *httptest.ResponseRecorder {
	w := httptest.NewRecorder()
	r := httptest.NewRequest("POST", "/generate", strings.NewReader(body))
	r.Header.Set("Content-Type", "application/json")
	r.Header.Set("X-Gia-Token", token)
	routes(s, false).ServeHTTP(w, r)
	return w
}

func TestHealthAndLimits(t *testing.T) {
	s := &server{token: "fixture"}
	for _, code := range []int{204, 200} {
		w := httptest.NewRecorder()
		routes(s, true).ServeHTTP(w, httptest.NewRequest("GET", "/ping", nil))
		if w.Code != code {
			t.Fatal(w.Code)
		}
		s.ready.Store(true)
	}
	if send(s, "", `{"prompt":"thin ice"}`).Code != 401 || send(s, s.token, strings.Repeat("x", 32769)).Code != 413 || send(s, s.token, "{}").Code != 400 {
		t.Fatal("validation")
	}
	s.busy.Store(true)
	if send(s, s.token, `{"prompt":"thin ice"}`).Code != 429 {
		t.Fatal("concurrent access")
	}
	w := httptest.NewRecorder()
	routes(s, true).ServeHTTP(w, httptest.NewRequest("POST", "/generate", nil))
	if w.Code != 404 {
		t.Fatal("health listener exposed generation")
	}
}

func TestStaging(t *testing.T) {
	root := t.TempDir()
	for _, name := range []string{"one", "two"} {
		if err := os.WriteFile(filepath.Join(root, name), []byte(name), 0600); err != nil {
			t.Fatal(err)
		}
	}
	dst := filepath.Join(t.TempDir(), "active")
	if err := stage(t.Context(), root, dst, []part{{"one", "x"}, {"missing", "y"}}); err == nil {
		t.Fatal("accepted missing weight")
	}
	if _, err := os.Stat(dst); !os.IsNotExist(err) {
		t.Fatal("partial stage was published")
	}
	if err := stage(t.Context(), root, dst, []part{{"one", "x"}, {"two", "y"}}); err != nil {
		t.Fatal(err)
	}
	if b, err := os.ReadFile(filepath.Join(dst, "x")); err != nil || string(b) != "one" {
		t.Fatal("staged content mismatch")
	}
	for m := range recipes {
		if j, ok := parse([]byte(`{"prompt":"test","model":"` + m + `"}`)); !ok || j.Model != m {
			t.Fatal("invalid model")
		}
	}
}
func TestEncode(t *testing.T) {
	ffmpeg, err := exec.LookPath(env("FFMPEG", "ffmpeg"))
	if err != nil {
		t.Fatal(err)
	}
	s := &server{dir: t.TempDir(), ffmpeg: ffmpeg, token: "fixture", model: "fasth3-v2", done: make(chan struct{})}
	fixture := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/generate":
			var j job
			if r.Header.Get("Origin") != "" || r.Header.Get("X-Gia-Token") != "" || json.NewDecoder(r.Body).Decode(&j) != nil || j.Prompt != "a lighthouse" || j.Seed != 42 || j.Frames != 124 || j.Model != "" {
				t.Error("unexpected upstream")
				w.WriteHeader(400)
				return
			}
			io.WriteString(w, `{"id":13}`)
		case "/api/jobs/13":
			io.WriteString(w, `{"stage":"done","frames":124,"audio":true,"width":832,"height":480}`)
		case "/api/jobs/13/frames":
			for _, n := range []uint32{832, 480, 0, 124} {
				binary.Write(w, binary.LittleEndian, n)
			}
			frame := bytes.Repeat([]byte{128}, 832*480*3)
			for i := 0; i < 124; i++ {
				w.Write(frame)
			}
		case "/api/jobs/13/audio":
			a := bytes.NewBufferString("RIFF")
			le := func(n int) { binary.Write(a, binary.LittleEndian, uint32(n)) }
			n := (32000 * 124 / 24) * 4
			le(36 + n)
			a.WriteString("WAVEfmt ")
			le(16)
			le(2<<16 | 1)
			le(32000)
			le(128000)
			le(16<<16 | 4)
			a.WriteString("data")
			le(n)
			a.Write(make([]byte, n))
			w.Write(a.Bytes())
		default:
			w.WriteHeader(404)
		}
	}))
	defer fixture.Close()
	s.base = fixture.URL
	s.client = fixture.Client()
	s.ready.Store(true)
	w := send(s, s.token, `{"prompt":"a lighthouse","model":"fasth3-v2","seed":42,"frames":124}`)
	if w.Code != 200 || w.Header().Get("Content-Type") != "video/mp4" || !bytes.Contains(w.Body.Bytes(), []byte("avc1")) || !bytes.Contains(w.Body.Bytes(), []byte("mp4a")) {
		t.Fatalf("failed to encode A/V, status %d length %d", w.Code, w.Body.Len())
	}
	if files, err := os.ReadDir(s.dir); err != nil || len(files) != 0 || s.busy.Load() {
		t.Fatal("clip cleanup")
	}
	if dest := os.Getenv("TEST_MP4"); dest != "" {
		if err := os.WriteFile(dest, w.Body.Bytes(), 0600); err != nil {
			t.Fatal(err)
		}
	}
}
