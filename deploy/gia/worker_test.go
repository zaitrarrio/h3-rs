package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"image"
	"image/jpeg"
	"image/png"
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

func testPicture(t *testing.T, width int, mime string) picture {
	t.Helper()
	buf := new(bytes.Buffer)
	im := image.NewRGBA(image.Rect(0, 0, width, 8))
	var err error
	if mime == "image/png" {
		err = png.Encode(buf, im)
	} else {
		err = jpeg.Encode(buf, im, nil)
	}
	if err != nil {
		t.Fatal(err)
	}
	return picture{Mime: mime, B64: base64.StdEncoding.EncodeToString(buf.Bytes())}
}

func TestConditioning(t *testing.T) {
	a, b := testPicture(t, 12, "image/png"), testPicture(t, 16, "image/jpeg")
	for _, tc := range []struct {
		mode, native, key string
		media             map[string]any
	}{
		{"i2v", "fl2va", "h3-plug4", map[string]any{"first_image": a}},
		{"fl2av", "fl2va", "h3-plug4", map[string]any{"first_image": a, "last_image": b}},
		{"ref2va", "ref2va", plugRefKey, map[string]any{"references": []picture{a, b}}},
	} {
		tc.media["prompt"], tc.media["orientation"], tc.media["mode"] = "p", "portrait", tc.mode
		data, _ := json.Marshal(tc.media)
		j, ok := parse(data)
		if !ok || j.Width != 480 || j.Height != 832 || j.Model != "h3-plug4" || j.engineKey() != tc.key {
			t.Fatal(tc.mode, "wrong engine or dimensions")
		}
		p := j.nativePayload()
		if p["task"] != tc.native || p["width"] != 480 || p["height"] != 832 {
			t.Fatal(tc.mode, "wrong task or size")
		}
		switch tc.mode {
		case "ref2va":
			refs := p["refs"].([]map[string]string)
			if len(refs) != 2 || refs[0]["kind"] != "image" || refs[0]["b64"] != a.B64 || refs[1]["b64"] != b.B64 || refs[1]["mime"] != b.Mime || p["first_image"] != nil {
				t.Fatal("reference order, kind or encoding lost")
			}
		default:
			if *p["first_image"].(*picture) != a || p["refs"] != nil {
				t.Fatal("missing first frame")
			}
			if tc.mode == "i2v" && p["last_image"] != nil || tc.mode == "fl2av" && *p["last_image"].(*picture) != b {
				t.Fatal("wrong last frame")
			}
		}
	}
}

func TestRejectBadConditioning(t *testing.T) {
	a := testPicture(t, 16, "image/png")
	for i, m := range []map[string]any{
		{"first_image": a},
		{"mode": "i2v", "model": "fasth3-v2", "first_image": a},
		{"mode": "i2v", "first_image": a, "last_image": a},
		{"mode": "i2v", "first_image": picture{"image/jpeg", a.B64}},
		{"mode": "i2v", "first_image": picture{"image/png", "%%%"}},
		{"mode": "i2v", "first_image": picture{"image/png", "AA=="}},
		{"mode": "i2v", "first_image": testPicture(t, 4097, "image/png")},
		{"mode": "i2v", "first_image": map[string]string{"mime": a.Mime, "b64": a.B64, "url": "https://example.test"}},
		{"mode": "fl2av", "first_image": a},
		{"mode": "fl2av", "first_image": a, "last_image": a, "references": []picture{a}},
		{"mode": "ref2va", "references": []picture{}},
		{"mode": "ref2va", "references": []picture{a, a, a, a, a}},
		{"mode": "ref2va", "references": []picture{a}, "last_image": a},
		{"mode": "ref2va", "model": plugRefKey, "references": []picture{a}},
		{"mode": "unknown"},
		{"orientation": "portrait", "width": 832},
		{"orientation": "square"},
	} {
		m["prompt"] = "p"
		body, _ := json.Marshal(m)
		if _, ok := parse(body); ok {
			t.Fatalf("invalid input %d accepted", i)
		}
	}
	remaining := 1
	if a.valid(&remaining) {
		t.Fatal("aggregate byte cap ignored")
	}
}

// The reference model uses its own table, transformer and cache key, while
// retaining the same Plug4 LoRA. No GPU or downloaded weights needed.
func TestReferenceEngine(t *testing.T) {
	s := &server{volume: t.TempDir(), dir: t.TempDir()}
	original := plugRefRecipe
	defer func() { plugRefRecipe = original }()
	digest := sha256.Sum256([]byte("test"))
	plugRefRecipe.tableHash = hex.EncodeToString(digest[:])
	for _, path := range []string{
		"weights/h3-base/tokenizer/x", "weights/h3-base/text_encoder/x",
		"weights/h3-base/vae/x", "weights/h3-base/audio_vae/x",
		"weights/h3-ref2va/transformer_ref/x",
		"h3-rs/plug4/generator_lora.safetensors",
		tableDir + "/h3-plug4-ref.adaln.safetensors",
	} {
		dest := filepath.Join(s.volume, path)
		if err := os.MkdirAll(filepath.Dir(dest), 0700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(dest, []byte("test"), 0600); err != nil {
			t.Fatal(err)
		}
	}
	args, err := s.prepare(t.Context(), plugRefKey)
	if err != nil {
		t.Fatal(err)
	}
	cmd := strings.Join(args, " ")
	for _, want := range []string{"--task ref2va", "--variant h3-plug4 ", "/active/transformer_ref ", "--weights mxfp8"} {
		if !strings.Contains(cmd, want) {
			t.Fatal("missing", want)
		}
	}
}
