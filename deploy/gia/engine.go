package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"sync"
	"time"
)

// Model paths are fixed relative to H3_VOLUME. They never come from request data.
type recipe struct{ tree, tableHash string }

var recipes = map[string]recipe{
	"fasth3-v2":       {"weights/h3-8step-mxfp8/transformer.safetensors", "4feb401438b8ef5b70ac974fed8cde1ca125079f3fc45cd59fff83e3365f878d"},
	"fasth3-qad-v2":   {"weights/fasth3-qad-v2/transformer", "f4c45936ca213d5a6372c6cc07bc02c9b08e8f55ca9b45854dd235e557f65158"},
	"fasth3-trim-fp8": {"weights/fasth3-trim-8step-fp8/transformer", "b632f70d51e69d7978d5b73265ff13d374876dbd3dae2af7da025ca6d9acc291"},
	"h3-plug4":        {"weights/h3-base/transformer", "858285464f775e6a912a9997ac429e22d53eb042907961aec1e36e40a16e0e33"},
}

// A process-cache identity, never a public model name. The matching F32
// revision is pinned in docs/runs/2026-12-14-runpod-pro6000-adaln-f32/sha256.txt.
const plugRefKey = "h3-plug4-ref"

var plugRefRecipe = recipe{"weights/h3-ref2va/transformer_ref", "462717c4fdcd72266d5dcf35a2b915762ef1639419ba413262d42478b911fb3d"}

const tableDir = "weights/h3-rs/tables/20261214-h3-1e859f1-f32"

type part struct{ src, dst string }

func stage(ctx context.Context, root, dest string, paths []part) error {
	// A failed copy only leaves data under the temporary directory.
	tmp, err := os.MkdirTemp(filepath.Dir(dest), "partial-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	var wg sync.WaitGroup
	tasks := make(chan part)
	errs := make(chan error, 1)
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for p := range tasks {
				if e := copyFile(ctx, p); e != nil {
					select {
					case errs <- e:
					default:
					}
					cancel()
					return
				}
			}
		}()
	}
	for _, p := range paths {
		src := filepath.Join(root, p.src)
		err = filepath.WalkDir(src, func(path string, entry os.DirEntry, e error) error {
			if e != nil {
				return e
			}
			if entry.IsDir() {
				return nil
			}
			if !entry.Type().IsRegular() {
				return errors.New("non-regular file in model")
			}
			rel, e := filepath.Rel(src, path)
			if e != nil {
				return e
			}
			dst := filepath.Join(tmp, p.dst, rel)
			if e = os.MkdirAll(filepath.Dir(dst), 0700); e != nil {
				return e
			}
			select {
			case tasks <- part{path, dst}:
				return nil
			case <-ctx.Done():
				return ctx.Err()
			}
		})
		if err != nil {
			cancel()
			break
		}
	}
	close(tasks)
	wg.Wait()
	select {
	case e := <-errs:
		return e
	default:
	}
	if err != nil {
		return err
	}
	if ctx.Err() != nil {
		return ctx.Err()
	}
	return os.Rename(tmp, dest)
}
func copyFile(ctx context.Context, p part) error {
	in, err := os.Open(p.src)
	if err != nil {
		return err
	}
	defer in.Close()
	st, err := in.Stat()
	if err != nil {
		return err
	}
	out, err := os.OpenFile(p.dst, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	defer out.Close()
	// Use ordinary reads so FUSE and local NVMe can overlap.
	buf := make([]byte, 2<<20)
	var size int64
	for {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		n, e := in.Read(buf)
		if n > 0 {
			if _, err = out.Write(buf[:n]); err != nil {
				return err
			}
			size += int64(n)
		}
		if e == io.EOF {
			break
		}
		if e != nil {
			return e
		}
	}
	if size != st.Size() {
		return io.ErrUnexpectedEOF
	}
	return out.Close()
}
func (s *server) prepare(ctx context.Context, key string) ([]string, error) {
	model, task := key, "t2va"
	cfg, ok := recipes[key]
	if key == plugRefKey {
		model, task, cfg, ok = "h3-plug4", "ref2va", plugRefRecipe, true
	}
	if !ok {
		return nil, errors.New("unsupported model")
	}
	root := s.volume
	common := filepath.Join(s.dir, "common")
	if _, e := os.Stat(common); os.IsNotExist(e) {
		var base []part
		for _, name := range []string{"tokenizer", "text_encoder", "vae", "audio_vae"} {
			base = append(base, part{"weights/h3-base/" + name, name})
		}
		if err := stage(ctx, root, common, base); err != nil {
			return nil, err
		}
	}
	variant := filepath.Join(s.dir, "active")
	if err := os.RemoveAll(variant); err != nil {
		return nil, err
	}
	transformer := "transformer"
	if model == "fasth3-v2" {
		transformer = "transformer.safetensors"
	} else if task == "ref2va" {
		transformer = "transformer_ref"
	}
	inputs := []part{{cfg.tree, transformer}, {tableDir + "/" + key + ".adaln.safetensors", "table.safetensors"}}
	if model == "h3-plug4" {
		inputs = append(inputs, part{"h3-rs/plug4/generator_lora.safetensors", "generator_lora.safetensors"})
	} else {
		src := filepath.Dir(cfg.tree)
		if model == "fasth3-v2" {
			src = "weights/h3-8step"
		}
		path := src + "/fastvideo_inference.json"
		if _, e := os.Stat(filepath.Join(root, path)); e == nil {
			inputs = append(inputs, part{path, "fastvideo_inference.json"})
		}
	}
	if err := stage(ctx, root, variant, inputs); err != nil {
		return nil, err
	}
	table := filepath.Join(variant, "table.safetensors")
	f, e := os.Open(table)
	if e != nil {
		return nil, e
	}
	defer f.Close()
	h := sha256.New()
	if _, e = io.Copy(h, f); e != nil {
		return nil, e
	}
	if hex.EncodeToString(h.Sum(nil)) != cfg.tableHash {
		return nil, errors.New("AdaLN revision mismatch")
	}
	args := []string{"serve", "--addr", "127.0.0.1:7860", "--backend", "cuda", "--model-dir", common, "--variant", model,
		"--variant-dir", variant, "--transformer", filepath.Join(variant, transformer), "--tables", table, "--task", task,
		"--encoder", "auto", "--encoder-weights", "int8", "--decoder-weights", "mxfp8", "--pv8", "--max-frames", "124", "--max-pixels", "399360"}
	if model == "h3-plug4" {
		args = append(args, "--weights", "mxfp8")
	}
	return args, nil
}
func (s *server) stop() {
	if s.cmd != nil {
		s.cmd.Process.Kill()
		<-s.done
		s.cmd = nil
	}
	s.model = ""
}
func (s *server) ensure(ctx context.Context, model string) error {
	// Called only at startup or under the exclusive render lease.
	if s.model == model && s.model != "" {
		select {
		case <-s.done:
		default:
			return nil
		}
	}
	s.stop()
	args, err := s.prepare(ctx, model)
	if err != nil {
		return err
	}
	cmd := exec.Command("/bin/h3", args...)
	cmd.Stderr = os.Stderr
	if err = cmd.Start(); err != nil {
		return err
	}
	s.cmd = cmd
	s.done = make(chan struct{})
	go func(done chan struct{}) { cmd.Wait(); close(done) }(s.done)
	defer func() {
		if s.model == "" {
			s.stop()
		}
	}()
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-s.done:
			return errors.New("engine exited")
		case <-time.After(time.Second):
		}
		var info struct {
			Ready bool
			Error *string
		}
		probe, cancel := context.WithTimeout(ctx, 3*time.Second)
		e := s.getJSON(probe, "/api/info", &info)
		cancel()
		if e != nil {
			continue
		}
		if info.Error != nil {
			return errors.New("model initialization failed")
		}
		if info.Ready {
			s.model = model
			return nil
		}
	}
}
func (s *server) getJSON(ctx context.Context, path string, out any) error {
	req, err := http.NewRequestWithContext(ctx, "GET", s.base+path, nil)
	if err != nil {
		return err
	}
	res, err := s.client.Do(req)
	if err != nil {
		return err
	}
	defer res.Body.Close()
	if res.StatusCode != 200 {
		return fmt.Errorf("engine status %d", res.StatusCode)
	}
	return json.NewDecoder(io.LimitReader(res.Body, 131072)).Decode(out)
}
func (s *server) download(ctx context.Context, url, path string, header []byte, limit int64) error {
	req, err := http.NewRequestWithContext(ctx, "GET", s.base+url, nil)
	if err != nil {
		return err
	}
	res, err := s.client.Do(req)
	if err != nil {
		return err
	}
	defer res.Body.Close()
	if res.StatusCode != 200 {
		return errors.New("missing output")
	}
	if len(header) > 0 {
		actual := make([]byte, len(header))
		if _, e := io.ReadFull(res.Body, actual); e != nil || !bytes.Equal(actual, header) {
			return errors.New("unexpected frame dimensions")
		}
	}
	f, e := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if e != nil {
		return e
	}
	n, e := io.Copy(f, io.LimitReader(res.Body, limit+1))
	closeErr := f.Close()
	if e != nil {
		return e
	}
	if n <= 0 || n > limit || (len(header) > 0 && n != limit) {
		return errors.New("invalid output size")
	}
	return closeErr
}
