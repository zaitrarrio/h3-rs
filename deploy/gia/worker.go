// RunPod load-balancing adapter. Never expose the native renderer API to clients.
package main

import (
	"bytes"
	"context"
	"crypto/subtle"
	"encoding/binary"
	"encoding/json"
	"io"
	"log"
	"mime"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
	"time"
	"unicode/utf8"
)

type job struct {
	Prompt string `json:"prompt"`
	Seed   uint32 `json:"seed"`
	Width  int    `json:"width"`
	Height int    `json:"height"`
	Frames int    `json:"frames"`
	FPS    int    `json:"fps"`
	Model  string `json:"model"`
}

func parse(b []byte) (job, bool) {
	j := job{Width: 832, Height: 480, Frames: 124, FPS: 24}
	var fields map[string]json.RawMessage
	if !utf8.Valid(b) || json.Unmarshal(b, &fields) != nil {
		return job{}, false
	}
	for k, v := range fields {
		switch k {
		case "prompt", "seed", "width", "height", "frames", "fps", "model":
		default:
			return job{}, false
		}
		if string(v) == "null" {
			return job{}, false
		}
	}
	if json.Unmarshal(b, &j) != nil {
		return job{}, false
	}
	if _, set := fields["model"]; set {
		if _, ok := recipes[j.Model]; !ok {
			return job{}, false
		}
	} else {
		j.Model = env("H3_MODEL", "fasth3-v2")
	}
	return j, strings.TrimSpace(j.Prompt) != "" && len(j.Prompt) <= 4096 && j.Width == 832 && j.Height == 480 && j.FPS == 24 && j.Frames == 124
}

type server struct {
	base, dir, token, ffmpeg, volume, model string
	cmd                                     *exec.Cmd
	done                                    chan struct{}
	client                                  *http.Client
	busy                                    atomic.Bool
	ready                                   atomic.Bool
}

func (s *server) health(w http.ResponseWriter, r *http.Request) {
	if !s.ready.Load() {
		w.WriteHeader(204)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	io.WriteString(w, `{"status":"healthy"}`)
}

func (s *server) generate(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Cache-Control", "private, no-store")
	if s.token != "" && subtle.ConstantTimeCompare([]byte(s.token), []byte(r.Header.Get("X-Gia-Token"))) != 1 {
		http.Error(w, "unauthorized", 401)
		return
	}
	if !s.ready.Load() {
		http.Error(w, "initializing", 503)
		return
	}
	mt, _, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil || mt != "application/json" {
		http.Error(w, "application/json required", 415)
		return
	}
	b, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 32768))
	if err != nil {
		http.Error(w, "invalid request size", 413)
		return
	}
	j, ok := parse(b)
	if !ok {
		http.Error(w, "invalid clip request", 400)
		return
	}
	if !s.busy.CompareAndSwap(false, true) {
		w.Header().Set("Retry-After", "5")
		http.Error(w, "busy", 429)
		return
	}
	defer s.busy.Store(false)
	dir, err := os.MkdirTemp(s.dir, "take-")
	if err != nil {
		http.Error(w, "temporary storage unavailable", 500)
		return
	}
	defer os.RemoveAll(dir)
	// Serialize model transitions with the render itself. A disconnected
	// request cannot permit another caller to interleave a new engine startup.
	ctx, cancel := context.WithTimeout(r.Context(), 590*time.Second)
	defer cancel()
	if err := s.ensure(ctx, j.Model); err != nil {
		log.Printf("could not load %s: %v", j.Model, err)
		http.Error(w, "model unavailable", 503)
		return
	}
	f := filepath.Join(dir, "clip")
	if !s.render(ctx, j, f) {
		s.stop()
		http.Error(w, "render failed", 502)
		return
	}
	args := []string{"-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "832x480", "-framerate", "24", "-i", f + ".rgb", "-i", f + ".wav", "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-threads", "4", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", f + ".mp4"}
	if err := exec.CommandContext(ctx, s.ffmpeg, args...).Run(); err != nil {
		http.Error(w, "media encode failed", 502)
		return
	}
	file, err := os.Open(f + ".mp4")
	if err != nil {
		http.Error(w, "missing output", 502)
		return
	}
	defer file.Close()
	st, err := file.Stat()
	if err != nil || st.Size() == 0 || st.Size() > 64<<20 {
		http.Error(w, "invalid output", 502)
		return
	}
	w.Header().Set("Content-Type", "video/mp4")
	w.Header().Set("Content-Length", strconv.FormatInt(st.Size(), 10))
	io.Copy(w, file)
}

func env(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}
func routes(s *server, healthOnly bool) *http.ServeMux {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /ping", s.health)
	if !healthOnly {
		mux.HandleFunc("POST /generate", s.generate)
	}
	return mux
}
func listen(port string, h http.Handler) {
	srv := &http.Server{Addr: ":" + port, Handler: h, ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 15 * time.Second, WriteTimeout: 610 * time.Second, IdleTimeout: 30 * time.Second, MaxHeaderBytes: 16384}
	log.Fatal(srv.ListenAndServe())
}
func (s *server) render(ctx context.Context, j job, f string) bool {
	payload, _ := json.Marshal(map[string]any{"prompt": j.Prompt, "seed": j.Seed, "frames": j.Frames, "width": j.Width, "height": j.Height, "task": "t2va"})
	req, err := http.NewRequestWithContext(ctx, "POST", s.base+"/api/generate", bytes.NewReader(payload))
	if err != nil {
		return false
	}
	req.Header.Set("Content-Type", "application/json")
	res, err := s.client.Do(req)
	if err != nil {
		return false
	}
	var ack struct {
		ID *uint64 `json:"id"`
	}
	err = json.NewDecoder(io.LimitReader(res.Body, 65536)).Decode(&ack)
	res.Body.Close()
	if err != nil || res.StatusCode != 200 || ack.ID == nil {
		return false
	}
	path := "/api/jobs/" + strconv.FormatUint(*ack.ID, 10)
	for {
		var state struct {
			Stage                 string
			Width, Height, Frames int
			Audio                 bool
		}
		if err := s.getJSON(ctx, path, &state); err != nil {
			return false
		}
		switch state.Stage {
		case "failed":
			return false
		case "done":
			if !state.Audio || state.Width != j.Width || state.Height != j.Height || state.Frames != j.Frames {
				return false
			}
			var header []byte
			for _, n := range []int{j.Width, j.Height, 0, j.Frames} {
				header = binary.LittleEndian.AppendUint32(header, uint32(n))
			}
			return s.download(ctx, path+"/frames?from=0", f+".rgb", header, int64(j.Width*j.Height*j.Frames*3)) == nil && s.download(ctx, path+"/audio", f+".wav", nil, 2<<20) == nil
		case "queued", "encoding", "preparing", "denoising", "decoding", "upscaling":
		default:
			return false
		}
		select {
		case <-time.After(250 * time.Millisecond):
		case <-ctx.Done():
			return false
		case <-s.done:
			return false
		}
	}
}

func main() {
	dir, err := os.MkdirTemp("", "h3-")
	if err != nil {
		log.Fatal(err)
	}
	defer os.RemoveAll(dir)
	s := &server{base: "http://127.0.0.1:7860", dir: dir, volume: env("H3_VOLUME", "/runpod-volume"), token: os.Getenv("GIA_TOKEN"), ffmpeg: "/bin/ffmpeg", client: &http.Client{Transport: &http.Transport{DisableKeepAlives: true}, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}}
	os.Unsetenv("GIA_TOKEN")
	p := env("PORT", "8080")
	hp := env("PORT_HEALTH", p)
	if hp != p {
		go listen(hp, routes(s, true))
	}
	go listen(p, routes(s, false))
	ctx, cancel := context.WithTimeout(context.Background(), 12*time.Minute)
	defer cancel()
	if e := s.ensure(ctx, env("H3_MODEL", "fasth3-v2")); e != nil {
		log.Fatal(e)
	}
	s.ready.Store(true)
	stop := make(chan os.Signal, 1)
	signal.Notify(stop, os.Interrupt, syscall.SIGTERM)
	<-stop
	s.ready.Store(false)
	// PID 1 exiting tears down the container's process namespace. On idle
	// shutdown explicitly reap the native worker before removing its files.
	if s.busy.CompareAndSwap(false, true) {
		s.stop()
	}
}
