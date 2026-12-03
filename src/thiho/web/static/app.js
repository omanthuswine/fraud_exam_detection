const state = {
  classes: [],
  currentClassId: null,
  currentClass: null,
  activeTab: "ingest",
  activeBatch: null,
  resultsBundle: null,
  filterMode: "all",
  searchQuery: "",
  selectedMssv: null,
  viewMode: "both", // both | header | fullpage
  zoomPct: 100,
  leftPageIdx: 0,
  leftTotalPages: 1,
  rightPageIdx: 0,
  rightTotalPages: 1,
};

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  if (!res.ok) {
    let msg = `Lỗi HTTP ${res.status}`;
    try {
      const data = await res.json();
      if (data && data.detail) msg = data.detail;
    } catch (_) {}
    throw new Error(msg);
  }
  const ct = res.headers.get("content-type") || "";
  if (ct.includes("application/json")) return res.json();
  return res;
}

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function openLightbox(src) {
  if (!src) return;
  document.getElementById("imgLightbox").src = src;
  document.getElementById("modalLightbox").classList.remove("hidden");
}

/* ==================== KHỞI TẠO HỆ THỐNG & SIDEBAR ==================== */
async function loadSystemInfo() {
  try {
    const info = await api("/api/system");
    if (info.has_demo_folder) {
      document.getElementById("btnQuickDemo").classList.remove("hidden");
    }
  } catch (err) {}
}

function sheetTypeLabel(code) {
  if (code === "gop") return "Phiếu gộp";
  if (code === "tracnghiem") return "Phiếu trắc nghiệm";
  if (code === "tuluan") return "Giấy tự luận";
  return "Chưa rõ mẫu giấy";
}

function describeDeviation(zVal) {
  if (zVal === null || zVal === undefined) return "Chưa đánh giá";
  if (zVal < -2.5) return "Khác biệt rất rõ";
  if (zVal < -2.0) return "Khác biệt đáng chú ý";
  if (zVal < -1.2) return "Hơi khác nhẹ";
  return "Bình thường";
}

async function refreshClassList(autoSelectId = null) {
  const data = await api("/api/classes");
  state.classes = data.classes || [];
  const box = document.getElementById("classList");
  if (state.classes.length === 0) {
    box.innerHTML = `<div style="color:#94a3b8;font-size:12px;padding:8px 4px;">Chưa có lớp nào. Hãy bấm "+ Tạo lớp mới" ở trên.</div>`;
    document.getElementById("emptyState").classList.remove("hidden");
    document.getElementById("classWorkspace").classList.add("hidden");
    state.currentClassId = null;
    return;
  }

  const targetId = autoSelectId || state.currentClassId || state.classes[0].id;
  box.innerHTML = state.classes
    .map((c) => {
      const flaggedTotal = (c.flagged_clear || 0) + (c.flagged_review || 0);
      const badge =
        flaggedTotal > 0
          ? `<span class="badge-mini-danger" title="Số sinh viên nghi vấn">${flaggedTotal} nghi vấn</span>`
          : c.has_results
          ? `<span style="color:#4ade80;font-weight:600;">Đã chấm</span>`
          : "";
      return `
      <div class="class-item ${c.id === targetId ? "active" : ""}" data-cid="${esc(c.id)}">
        <div class="class-item-title">${esc(c.name)}</div>
        <div class="class-item-meta">
          <span>${c.num_students} SV · ${c.num_exams} bài</span>
          ${badge}
        </div>
      </div>`;
    })
    .join("");

  box.querySelectorAll(".class-item").forEach((el) => {
    el.addEventListener("click", () => selectClass(el.dataset.cid));
  });

  if (targetId && targetId !== state.currentClassId) {
    await selectClass(targetId);
  }
}

async function selectClass(classId) {
  state.currentClassId = classId;
  document.querySelectorAll(".class-item").forEach((el) => {
    el.classList.toggle("active", el.dataset.cid === classId);
  });
  document.getElementById("emptyState").classList.add("hidden");
  document.getElementById("classWorkspace").classList.remove("hidden");
  document.getElementById("batchReviewCard").classList.add("hidden");
  state.activeBatch = null;

  await reloadCurrentClass();
}

async function reloadCurrentClass() {
  if (!state.currentClassId) return;
  const cls = await api(`/api/classes/${state.currentClassId}`);
  state.currentClass = cls;

  document.getElementById("clsTitle").textContent = cls.name;
  const metaParts = [cls.course_code, cls.semester].filter(Boolean);
  const badgeEl = document.getElementById("clsMetaBadge");
  badgeEl.textContent = metaParts.join(" · ") || cls.id;

  const sessText = cls.sessions.length > 0 ? cls.sessions.join(", ") : "Chưa có bài thi";
  document.getElementById("clsSubStats").textContent =
    `${cls.num_students} sinh viên · ${cls.num_exams} bài thi · Các đợt: ${sessText}` +
    (cls.detected_exam_label ? ` · ${cls.detected_exam_label}` : "") +
    (cls.last_run_at ? ` · Chấm lúc ${cls.last_run_at}` : "");

  renderRoster(cls);
  renderBatchHistory(cls.batches || []);

  if (cls.has_results) {
    await loadResultsBundle();
  } else {
    state.resultsBundle = null;
    document.getElementById("noResultsBox").classList.remove("hidden");
    document.getElementById("resultsContent").classList.add("hidden");
  }
}

function switchTab(tabName) {
  state.activeTab = tabName;
  document.getElementById("tabBtnIngest").classList.toggle("active", tabName === "ingest");
  document.getElementById("tabBtnReview").classList.toggle("active", tabName === "review");
  document.getElementById("tabIngest").classList.toggle("hidden", tabName !== "ingest");
  document.getElementById("tabReview").classList.toggle("hidden", tabName !== "review");
}

/* ==================== BẢNG ROSTER & LỊCH SỬ TÁCH LÔ PDF ==================== */
function renderRoster(cls) {
  document.getElementById("rosterCount").textContent = cls.num_students;
  const sessions = cls.sessions || [];
  document.getElementById("rosterSessionsInfo").textContent =
    sessions.length > 0 ? `Đợt thi: ${sessions.join(" | ")}` : "";

  const dlAll = document.getElementById("lnkDownloadAllZip");
  if (dlAll) {
    if (cls.num_exams > 0) {
      dlAll.href = `/api/classes/${encodeURIComponent(cls.id)}/export/exams-zip`;
      dlAll.classList.remove("hidden");
    } else {
      dlAll.classList.add("hidden");
    }
  }

  const wrap = document.getElementById("rosterTableWrap");
  if (!cls.roster || cls.roster.length === 0) {
    wrap.innerHTML = `<div style="padding:20px;text-align:center;color:#64748b;">Chưa có bài thi nào trong lớp. Hãy tách xấp PDF hoặc nhập tệp ZIP ở trên.</div>`;
    return;
  }

  const thSessions = sessions.map((s) => `<th style="text-align:center">${esc(s)}</th>`).join("");
  const rows = cls.roster
    .map((r, idx) => {
      const cells = sessions
        .map((s) => {
          const ok = r.sessions.includes(s);
          return `<td style="text-align:center;color:${ok ? "#16a34a" : "#cbd5e1"};font-weight:700">${ok ? "✓" : "—"}</td>`;
        })
        .join("");
      return `<tr>
        <td>${idx + 1}</td>
        <td><code>${esc(r.mssv)}</code></td>
        <td>${esc(r.student)}</td>
        <td style="text-align:center"><strong>${r.sessions.length}</strong></td>
        ${cells}
      </tr>`;
    })
    .join("");

  wrap.innerHTML = `
    <table class="clean-table">
      <thead>
        <tr><th>#</th><th>MSSV</th><th>Thư mục sinh viên</th><th style="text-align:center">Tổng bài</th>${thSessions}</tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>`;
}

function renderBatchHistory(batches) {
  const wrap = document.getElementById("batchHistoryWrap");
  const list = document.getElementById("batchHistoryList");
  if (!batches || batches.length === 0) {
    wrap.classList.add("hidden");
    return;
  }
  wrap.classList.remove("hidden");
  list.innerHTML = batches
    .slice(0, 5)
    .map((b) => {
      const stBadge =
        b.status === "committed"
          ? `<span class="pill pill-ok">Đã cắt lưu</span>`
          : `<span class="pill pill-warn">Chờ xác nhận (${b.needs_review_count} trang cần xem)</span>`;
      const dlBtn =
        b.status === "committed"
          ? `<a class="btn btn-outline btn-xs" href="/api/classes/${encodeURIComponent(state.currentClassId)}/export/exams-zip?session=${encodeURIComponent(b.session_name)}" target="_blank">Tải về (.zip)</a>`
          : "";
      return `
        <div class="batch-hist-item">
          <span>Đợt <strong>${esc(b.session_name)}</strong> · ${b.total_pages} trang ${stBadge}</span>
          <span class="inline-group">${dlBtn}<button class="btn btn-outline btn-xs btn-open-batch" data-bid="${esc(b.batch_id)}">Xem / Sửa</button></span>
        </div>`;
    })
    .join("");

  list.querySelectorAll(".btn-open-batch").forEach((btn) => {
    btn.addEventListener("click", () => openBatchReview(btn.dataset.bid));
  });
}

/* ==================== RÀ SOÁT & XÁC NHẬN TÁCH TRANG PDF ==================== */
async function openBatchReview(batchId) {
  const batch = await api(`/api/classes/${state.currentClassId}/batches/${batchId}`);
  state.activeBatch = batch;

  const card = document.getElementById("batchReviewCard");
  card.classList.remove("hidden");
  document.getElementById("batchReviewTitle").textContent =
    `Rà soát nhận diện MSSV — Đợt thi '${batch.session_name}' (${batch.total_pages} trang)`;

  const chk = document.getElementById("chkOnlyNeedsReview");
  const needCnt = batch.pages.filter((p) => p.needs_review).length;
  chk.checked = needCnt > 0 && needCnt < batch.pages.length;

  renderBatchPages();
  card.scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderBatchPages() {
  const batch = state.activeBatch;
  if (!batch) return;
  const onlyRev = document.getElementById("chkOnlyNeedsReview").checked;
  const needCnt = batch.pages.filter((p) => p.needs_review && !p.skip).length;
  const okCnt = batch.pages.length - needCnt;

  document.getElementById("batchReviewSummary").innerHTML =
    `Tự nhận diện rõ: <strong style="color:#16a34a">${okCnt} trang</strong> · Cần mắt người lướt kiểm tra: <strong style="color:#d97706">${needCnt} trang</strong>. (Bấm vào ảnh cắt để phóng to chữ viết tay).`;

  const container = document.getElementById("batchPagesList");
  const visible = batch.pages.filter((p) => !onlyRev || p.needs_review || !/^\d{8}$/.test(p.assigned_mssv || ""));

  if (visible.length === 0) {
    container.innerHTML = `<div style="padding:18px;text-align:center;color:#16a34a;font-weight:600;">Tất cả các trang đều đạt độ tin cậy cao! Bấm "Xác nhận & Cắt lưu vào lớp" để hoàn tất.</div>`;
    return;
  }

  container.innerHTML = visible
    .map((p) => {
      const valid8 = /^\d{8}$/.test(p.assigned_mssv || "");
      const warnCls = p.needs_review || !valid8 ? "needs-review" : "";
      const imgSrc = p.preview_b64 ? `data:image/jpeg;base64,${p.preview_b64}` : "";
      const issuesHtml =
        p.issues && p.issues.length > 0
          ? `<div style="color:#b45309;font-size:12px;margin-top:4px;">Cần kiểm tra: ${esc(p.issues.join("; "))}</div>`
          : `<div style="color:#15803d;font-size:12px;margin-top:4px;">Độ tin cậy ${Math.round(p.confidence * 100)}%</div>`;

      return `
        <div class="batch-page-row ${warnCls}" data-iid="${esc(p.item_id)}">
          <div>
            <strong>${esc(p.source_name)}</strong>
            <div style="font-size:12px;color:#64748b;">Trang ${p.page_index + 1} · ${esc(sheetTypeLabel(p.sheet_type))}</div>
            ${issuesHtml}
          </div>

          <div>
            ${
              imgSrc
                ? `<img src="${imgSrc}" class="batch-page-img" alt="Đầu trang" data-zoom="${imgSrc}" />`
                : `<div class="muted-text">Không có ảnh xem trước</div>`
            }
          </div>

          <div class="mssv-edit-box">
            <label style="font-size:12px;font-weight:600;">MSSV (8 chữ số):</label>
            <input type="text" maxlength="8" class="input-ctrl mssv-input ${!valid8 && !p.skip ? "invalid" : ""}"
                   data-iid="${esc(p.item_id)}" value="${esc(p.assigned_mssv)}" ${p.skip ? "disabled" : ""} placeholder="8 chữ số" />
            <label class="checkbox-inline" style="font-size:12px;">
              <input type="checkbox" class="chk-skip-page" data-iid="${esc(p.item_id)}" ${p.skip ? "checked" : ""} />
              <span>Bỏ qua trang này (nháp/bìa)</span>
            </label>
          </div>
        </div>`;
    })
    .join("");

  container.querySelectorAll(".batch-page-img").forEach((img) => {
    img.addEventListener("click", () => openLightbox(img.dataset.zoom));
  });

  container.querySelectorAll(".mssv-input").forEach((inp) => {
    inp.addEventListener("input", () => {
      const p = batch.pages.find((x) => x.item_id === inp.dataset.iid);
      if (p) {
        p.assigned_mssv = inp.value.trim();
        inp.classList.toggle("invalid", !/^\d{8}$/.test(p.assigned_mssv) && !p.skip);
      }
    });
  });

  container.querySelectorAll(".chk-skip-page").forEach((chk) => {
    chk.addEventListener("change", () => {
      const p = batch.pages.find((x) => x.item_id === chk.dataset.iid);
      if (p) {
        p.skip = chk.checked;
        renderBatchPages();
      }
    });
  });
}

/* ==================== THEO DÕI TÁC VỤ CHẠY NGẦM ==================== */
function pollJob(jobId, onComplete) {
  const banner = document.getElementById("jobBanner");
  const titleEl = document.getElementById("jobTitle");
  const pctEl = document.getElementById("jobPctText");
  const fillEl = document.getElementById("jobProgressFill");
  const msgEl = document.getElementById("jobMessage");
  const btnRun = document.getElementById("btnRunCheck");

  banner.classList.remove("hidden");
  btnRun.disabled = true;

  const timer = setInterval(async () => {
    try {
      const job = await api(`/api/jobs/${jobId}`);
      titleEl.textContent = `${job.title} (${job.elapsed_sec}s)`;
      pctEl.textContent = `${job.progress}%`;
      fillEl.style.width = `${job.progress}%`;
      msgEl.textContent = job.message || "";

      if (job.status === "completed") {
        clearInterval(timer);
        btnRun.disabled = false;
        setTimeout(() => banner.classList.add("hidden"), 1800);
        if (onComplete) await onComplete(job.result || {});
      } else if (job.status === "failed") {
        clearInterval(timer);
        btnRun.disabled = false;
        alert(`Tác vụ gặp lỗi: ${job.error}`);
        banner.classList.add("hidden");
      }
    } catch (err) {
      clearInterval(timer);
      btnRun.disabled = false;
      banner.classList.add("hidden");
    }
  }, 850);
}

/* ==================== TAB 2: DUYỆT KẾT QUẢ & SIDE-BY-SIDE VIEWER ==================== */
async function loadResultsBundle() {
  const bundle = await api(`/api/classes/${state.currentClassId}/results`);
  state.resultsBundle = bundle;

  document.getElementById("noResultsBox").classList.add("hidden");
  document.getElementById("resultsContent").classList.remove("hidden");

  document.getElementById("lnkExportCsv").href = `/api/classes/${state.currentClassId}/export/csv`;
  document.getElementById("lnkExportHtml").href = `/api/classes/${state.currentClassId}/export/html`;

  updateKpiNumbers();
  renderStudentList();

  const list = getFilteredStudents();
  if (list.length > 0) {
    const keep = list.find((s) => s.mssv === state.selectedMssv);
    selectStudent(keep ? keep.mssv : list[0].mssv);
  }
}

function updateKpiNumbers() {
  const students = (state.resultsBundle && state.resultsBundle.students) || [];
  let clearCnt = 0;
  let reviewCnt = 0;
  let confirmedCnt = 0;
  let cleanCnt = 0;

  for (const s of students) {
    const dec = (s.review && s.review.decision) || "pending";
    if (dec === "confirmed") confirmedCnt++;
    if (s.ket_luan === "CÓ THỂ THI HỘ" && dec !== "cleared") {
      if (s.muc === "Rõ") clearCnt++;
      else reviewCnt++;
    } else {
      cleanCnt++;
    }
  }

  document.getElementById("valTotal").textContent = students.length;
  document.getElementById("valClear").textContent = clearCnt;
  document.getElementById("valReview").textContent = reviewCnt;
  document.getElementById("valConfirmed").textContent = confirmedCnt;
  document.getElementById("valClean").textContent = cleanCnt;
}

function getFilteredStudents() {
  const students = (state.resultsBundle && state.resultsBundle.students) || [];
  const q = state.searchQuery.trim().toLowerCase();
  return students.filter((s) => {
    if (q && !s.student.toLowerCase().includes(q) && !s.mssv.toLowerCase().includes(q)) {
      return false;
    }
    const dec = (s.review && s.review.decision) || "pending";
    if (state.filterMode === "flagged_clear") {
      return s.ket_luan === "CÓ THỂ THI HỘ" && s.muc === "Rõ" && dec !== "cleared";
    }
    if (state.filterMode === "flagged_review") {
      return s.ket_luan === "CÓ THỂ THI HỘ" && s.muc !== "Rõ" && dec !== "cleared";
    }
    if (state.filterMode === "confirmed") {
      return dec === "confirmed";
    }
    if (state.filterMode === "clean") {
      return s.ket_luan !== "CÓ THỂ THI HỘ" || dec === "cleared";
    }
    return true;
  });
}

function renderStudentList() {
  const list = getFilteredStudents();
  const box = document.getElementById("studentRows");
  if (list.length === 0) {
    box.innerHTML = `<div style="padding:20px;text-align:center;color:#64748b;">Không có sinh viên nào khớp bộ lọc.</div>`;
    return;
  }

  box.innerHTML = list
    .map((s) => {
      const dec = (s.review && s.review.decision) || "pending";
      let badgeHtml = `<span class="pill pill-neutral">${esc(s.ket_luan)}</span>`;
      if (dec === "confirmed") {
        badgeHtml = `<span class="pill pill-danger"><span class="dot dot-danger"></span>Vi phạm</span>`;
      } else if (dec === "cleared") {
        badgeHtml = `<span class="pill pill-ok"><span class="dot dot-ok"></span>Hợp lệ</span>`;
      } else if (s.ket_luan === "CÓ THỂ THI HỘ") {
        badgeHtml =
          s.muc === "Rõ"
            ? `<span class="pill pill-danger"><span class="dot dot-danger"></span>Nghi vấn rõ</span>`
            : `<span class="pill pill-warn"><span class="dot dot-warn"></span>Cần xem</span>`;
      } else if (s.ket_luan === "Không thi hộ") {
        badgeHtml = `<span class="pill pill-neutral">Bình thường</span>`;
      }

      const isFlagged = s.ket_luan === "CÓ THỂ THI HỘ";
      const devMain = s.deviant_M1 || s.deviant_M2 || s.deviant_hoten;
      const rightMeta = isFlagged && devMain ? `Đợt nghi vấn: ${devMain}` : "";

      return `
        <div class="st-row ${s.mssv === state.selectedMssv ? "selected" : ""}" data-mssv="${esc(s.mssv)}">
          <div class="st-row-top">
            <span>${esc(s.student)}</span>
            ${badgeHtml}
          </div>
          <div class="st-row-sub">
            <span>${s.num_exams} đợt thi</span>
            <span>${esc(rightMeta)}</span>
          </div>
        </div>`;
    })
    .join("");

  box.querySelectorAll(".st-row").forEach((el) => {
    el.addEventListener("click", () => selectStudent(el.dataset.mssv));
  });
}

function selectStudent(mssv) {
  state.selectedMssv = mssv;
  document.querySelectorAll(".st-row").forEach((el) => {
    el.classList.toggle("selected", el.dataset.mssv === mssv);
  });

  const s = ((state.resultsBundle && state.resultsBundle.students) || []).find((x) => x.mssv === mssv);
  if (!s) {
    document.getElementById("viewerPlaceholder").classList.remove("hidden");
    document.getElementById("viewerActive").classList.add("hidden");
    return;
  }

  document.getElementById("viewerPlaceholder").classList.add("hidden");
  document.getElementById("viewerActive").classList.remove("hidden");

  const isFlagged = s.ket_luan === "CÓ THỂ THI HỘ";
  const statusLabel = isFlagged
    ? s.muc === "Rõ"
      ? "Nghi vấn rõ"
      : "Cần xem thêm"
    : s.ket_luan === "Không thi hộ"
    ? "Bình thường"
    : s.ket_luan;
  document.getElementById("vwStudentTitle").textContent = `${s.student} — ${statusLabel}`;

  const worstEssayZ =
    s.z_M1 !== null && s.z_M2 !== null
      ? Math.min(s.z_M1, s.z_M2)
      : s.z_M1 !== null
      ? s.z_M1
      : s.z_M2;
  const essayAlert = worstEssayZ !== null && worstEssayZ < -2.0;
  const headerAlert = s.z_hoten !== null && s.z_hoten < -2.0;
  const devSess = s.deviant_M1 || s.deviant_M2 || s.deviant_hoten;

  if (isFlagged) {
    const reasons = [];
    if (essayAlert) reasons.push("bài làm tự luận");
    if (headerAlert) reasons.push("họ tên/chữ ký đầu trang");
    document.getElementById("vwScoresLine").textContent =
      `Phát hiện khác biệt ở ${reasons.join(" và ") || "nét chữ"}` + (devSess ? ` · Đợt nghi vấn: ${devSess}` : "");
    document.getElementById("vwSystemNotes").textContent = "";
  } else if (s.ket_luan === "Không thi hộ") {
    document.getElementById("vwScoresLine").textContent = "Nét chữ nhất quán giữa các đợt thi.";
    document.getElementById("vwSystemNotes").textContent = "";
  } else {
    document.getElementById("vwScoresLine").textContent = "Không đủ bài thi để đối chiếu.";
    document.getElementById("vwSystemNotes").textContent = "";
  }

  // Trạng thái giảng viên duyệt
  const rv = s.review || { decision: "pending", note: "" };
  updateDecisionButtonsUI(rv.decision);
  document.getElementById("inpTeacherNote").value = rv.note || "";

  // Đổ danh sách đợt thi vào 2 dropdown Trái & Phải
  const exams = s.exams || [];
  const selL = document.getElementById("selExamLeft");
  const selR = document.getElementById("selExamRight");
  const optsHtml = exams
    .map((ex) => `<option value="${esc(ex.session)}">${esc(ex.session)} (${ex.num_pages} trang)</option>`)
    .join("");
  selL.innerHTML = optsHtml;
  selR.innerHTML = optsHtml;

  if (exams.length >= 2) {
    // Tự động chọn cặp bài lệch nhất đặt cạnh nhau, ưu tiên đưa bài bị nghi lệch sang bên Phải
    const lowPair = s.lowest_pair_M1 || s.lowest_pair_hoten || [exams[0].session, exams[1].session];
    const devSess = s.deviant_M1 || s.deviant_hoten;
    let leftS = lowPair[0];
    let rightS = lowPair[1];
    if (devSess && leftS === devSess && rightS !== devSess) {
      [leftS, rightS] = [rightS, leftS];
    }
    selL.value = leftS;
    selR.value = rightS;
  } else if (exams.length === 1) {
    selL.value = exams[0].session;
    selR.value = exams[0].session;
  }

  state.leftPageIdx = 0;
  state.rightPageIdx = 0;
  renderSideBySide(s);
}

function updateDecisionButtonsUI(dec) {
  const bConf = document.getElementById("btnDecConfirmed");
  const bClear = document.getElementById("btnDecCleared");
  const bPend = document.getElementById("btnDecPending");
  bConf.className = `btn btn-sm td-btn ${dec === "confirmed" ? "active-confirmed" : ""}`;
  bClear.className = `btn btn-sm td-btn ${dec === "cleared" ? "active-cleared" : ""}`;
  bPend.className = `btn btn-sm td-btn ${dec === "pending" ? "active-pending" : ""}`;
}

async function saveReviewDecision(newDecision = null) {
  if (!state.currentClassId || !state.selectedMssv) return;
  const s = state.resultsBundle.students.find((x) => x.mssv === state.selectedMssv);
  if (!s) return;
  const decision = newDecision || (s.review && s.review.decision) || "pending";
  const note = document.getElementById("inpTeacherNote").value;

  const saved = await api(`/api/classes/${state.currentClassId}/students/${state.selectedMssv}/review`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ decision, note }),
  });

  s.review = saved;
  updateDecisionButtonsUI(saved.decision);
  updateKpiNumbers();
  renderStudentList();
  refreshClassList(state.currentClassId);

  const toast = document.getElementById("lblSaveToast");
  toast.classList.remove("hidden");
  setTimeout(() => toast.classList.add("hidden"), 1600);
}

function renderPairChips(s) {
  const bar = document.getElementById("vwPairChips");
  const chips = [];
  const refPairs = (s.pairs_M1 && s.pairs_M1.length > 0) ? s.pairs_M1 : (s.pairs_hoten || []);
  if (refPairs.length > 0) {
    const sorted = [...refPairs].sort((x, y) => x.score - y.score);
    sorted.forEach((p, idx) => {
      const hint = idx === 0 ? " — khác nhau nhiều nhất" : idx === sorted.length - 1 ? " — giống nhau nhất" : "";
      chips.push(`
        <button class="pair-chip ${idx === 0 ? "worst" : ""}" data-a="${esc(p.a)}" data-b="${esc(p.b)}">
          So sánh ${esc(p.a)} và ${esc(p.b)}${hint}
        </button>`);
    });
  }

  bar.innerHTML = chips.join("");
  bar.querySelectorAll(".pair-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("selExamLeft").value = btn.dataset.a;
      document.getElementById("selExamRight").value = btn.dataset.b;
      state.leftPageIdx = 0;
      state.rightPageIdx = 0;
      renderSideBySide(s);
    });
  });
}

function renderSideBySide(s) {
  if (!s) {
    s = ((state.resultsBundle && state.resultsBundle.students) || []).find((x) => x.mssv === state.selectedMssv);
  }
  if (!s) return;

  const leftSess = document.getElementById("selExamLeft").value;
  const rightSess = document.getElementById("selExamRight").value;
  renderOneColumn("left", s, leftSess, state.leftPageIdx);
  renderOneColumn("right", s, rightSess, state.rightPageIdx);
}

function renderOneColumn(side, s, session, pageIdx) {
  const isLeft = side === "left";
  const titleEl = document.getElementById(isLeft ? "lblLeftTitle" : "lblRightTitle");
  const navEl = document.getElementById(isLeft ? "navLeftPage" : "navRightPage");
  const pageLblEl = document.getElementById(isLeft ? "lblLeftPage" : "lblRightPage");
  const canvas = document.getElementById(isLeft ? "canvasLeft" : "canvasRight");

  const exMeta = (s.exams || []).find((e) => e.session === session);
  if (!exMeta) {
    titleEl.textContent = "Không có bài";
    canvas.innerHTML = "";
    navEl.classList.add("hidden");
    return;
  }

  const isFlagged = s.ket_luan === "CÓ THỂ THI HỘ";
  const isDev =
    isFlagged && (session === s.deviant_M1 || session === s.deviant_M2 || session === s.deviant_hoten);
  titleEl.innerHTML = `${esc(session)} ${
    isDev ? `<span class="pill pill-danger" style="margin-left:6px">Đợt nghi vấn</span>` : ""
  }`;

  const cid = encodeURIComponent(state.currentClassId);
  const mssv = encodeURIComponent(s.mssv);
  const sess = encodeURIComponent(session);
  const widthStyle = `width:${state.zoomPct}%;max-width:none;`;

  if (state.viewMode === "fullpage") {
    navEl.classList.remove("hidden");
    const totalP = Math.max(exMeta.num_pages || 1, 1);
    const clampedP = Math.max(0, Math.min(pageIdx, totalP - 1));
    if (isLeft) {
      state.leftPageIdx = clampedP;
      state.leftTotalPages = totalP;
    } else {
      state.rightPageIdx = clampedP;
      state.rightTotalPages = totalP;
    }
    pageLblEl.textContent = `Trang ${clampedP + 1}/${totalP}`;
    const pageUrl = `/api/classes/${cid}/students/${mssv}/exams/${sess}/page/${clampedP}`;
    canvas.innerHTML = `<img src="${pageUrl}" class="sbs-img" style="${widthStyle}" data-zoom="${pageUrl}" alt="Trang gốc" />`;
  } else if (state.viewMode === "header") {
    navEl.classList.add("hidden");
    const hdrUrl = `/api/classes/${cid}/students/${mssv}/exams/${sess}/preview/header`;
    const stripsUrl = `/api/classes/${cid}/students/${mssv}/exams/${sess}/strips`;
    canvas.innerHTML = `
      <div class="sbs-sec-label">Ảnh gốc vùng Họ tên, Ngày sinh &amp; Chữ ký:</div>
      ${
        exMeta.has_header
          ? `<img src="${hdrUrl}" class="sbs-img" style="${widthStyle}" data-zoom="${hdrUrl}" alt="Vùng tên" />`
          : `<div class="muted-text">Không có ảnh vùng thông tin đầu trang</div>`
      }
      <div class="sbs-sec-label">Các mảnh chữ sạch AI đã tách (xoá dòng kẻ &amp; gạch xoá):</div>
      ${
        exMeta.has_header
          ? `<img src="${stripsUrl}" class="sbs-img" style="${widthStyle}" data-zoom="${stripsUrl}" alt="Mảnh cắt sạch" />`
          : `<div class="muted-text">—</div>`
      }`;
  } else {
    navEl.classList.add("hidden");
    const hdrUrl = `/api/classes/${cid}/students/${mssv}/exams/${sess}/preview/header`;
    const workUrl = `/api/classes/${cid}/students/${mssv}/exams/${sess}/preview/work`;
    canvas.innerHTML = `
      <div class="sbs-sec-label">1. Vùng Họ tên &amp; Chữ ký đầu trang:</div>
      ${
        exMeta.has_header
          ? `<img src="${hdrUrl}" class="sbs-img" style="${widthStyle}" data-zoom="${hdrUrl}" alt="Vùng tên" />`
          : `<div class="muted-text">Không có ảnh vùng thông tin</div>`
      }
      <div class="sbs-sec-label">2. Vùng bài làm Tự luận (${exMeta.strokes} nét):</div>
      ${
        exMeta.has_work_preview
          ? `<img src="${workUrl}" class="sbs-img" style="${widthStyle}" data-zoom="${workUrl}" alt="Bài làm" />`
          : `<div class="muted-text">Không có chữ ở vùng bài làm tự luận (hoặc đề thuần trắc nghiệm)</div>`
      }`;
  }

  canvas.querySelectorAll(".sbs-img").forEach((img) => {
    img.addEventListener("click", () => openLightbox(img.dataset.zoom));
  });
}

/* ==================== GẮN SỰ KIỆN TƯƠNG TÁC ==================== */
document.addEventListener("DOMContentLoaded", async () => {
  // Tabs
  document.getElementById("tabBtnIngest").addEventListener("click", () => switchTab("ingest"));
  document.getElementById("tabBtnReview").addEventListener("click", () => switchTab("review"));

  // Modal tạo lớp
  document.getElementById("btnNewClass").addEventListener("click", () => {
    document.getElementById("modalNewClass").classList.remove("hidden");
    document.getElementById("inpNewClassName").focus();
  });
  document.getElementById("btnCancelModal").addEventListener("click", () => {
    document.getElementById("modalNewClass").classList.add("hidden");
  });
  document.getElementById("formCreateClass").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const created = await api("/api/classes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: document.getElementById("inpNewClassName").value,
          course_code: document.getElementById("inpNewCourseCode").value,
          semester: document.getElementById("inpNewSemester").value,
        }),
      });
      document.getElementById("modalNewClass").classList.add("hidden");
      e.target.reset();
      await refreshClassList(created.id);
      switchTab("ingest");
    } catch (err) {
      alert(err.message);
    }
  });

  // Nạp nhanh lớp mẫu AIT2004_2 từ data/data_thi
  document.getElementById("btnQuickDemo").addEventListener("click", async () => {
    try {
      const btn = document.getElementById("btnQuickDemo");
      btn.disabled = true;
      btn.textContent = "Đang nạp lớp mẫu...";
      const created = await api("/api/classes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: "Lớp mẫu AIT2004_2",
          course_code: "AIT2004",
          semester: "HK1 2026-2027",
        }),
      });
      await api(`/api/classes/${created.id}/import-folder`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ folder_path: "data/data_thi" }),
      });
      btn.disabled = false;
      btn.textContent = "Nạp lớp mẫu AIT2004_2";
      await refreshClassList(created.id);
    } catch (err) {
      alert(err.message);
      document.getElementById("btnQuickDemo").disabled = false;
    }
  });

  // Xoá lớp
  document.getElementById("btnDeleteClass").addEventListener("click", async () => {
    if (!state.currentClassId) return;
    if (!confirm("Bạn có chắc muốn xoá toàn bộ dữ liệu của lớp này khỏi ứng dụng?")) return;
    await api(`/api/classes/${state.currentClassId}`, { method: "DELETE" });
    state.currentClassId = null;
    await refreshClassList();
  });

  // Upload xấp PDF scan cả lớp -> đọc MSSV
  document.getElementById("formBatchPdf").addEventListener("submit", async (e) => {
    e.preventDefault();
    const sess = document.getElementById("inpSessionName").value.trim();
    const files = document.getElementById("inpBatchFiles").files;
    if (!sess || !files.length) return;

    const fd = new FormData();
    fd.append("session_name", sess);
    for (const f of files) fd.append("files", f);

    try {
      const out = await api(`/api/classes/${state.currentClassId}/batches/upload`, {
        method: "POST",
        body: fd,
      });
      pollJob(out.job_id, async () => {
        await reloadCurrentClass();
        await openBatchReview(out.batch_id);
      });
    } catch (err) {
      alert(err.message);
    }
  });

  // Điều khiển bảng rà soát MSSV
  document.getElementById("chkOnlyNeedsReview").addEventListener("change", renderBatchPages);
  document.getElementById("btnCloseBatchReview").addEventListener("click", () => {
    document.getElementById("batchReviewCard").classList.add("hidden");
  });
  document.getElementById("btnCommitBatch").addEventListener("click", async () => {
    if (!state.activeBatch) return;
    try {
      const res = await api(
        `/api/classes/${state.currentClassId}/batches/${state.activeBatch.batch_id}/commit`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            session_name: state.activeBatch.session_name,
            pages: state.activeBatch.pages.map((p) => ({
              item_id: p.item_id,
              assigned_mssv: p.assigned_mssv,
              skip: p.skip,
            })),
          }),
        }
      );
      alert(
        `Đã cắt và lưu thành công ${res.pages_written} trang vào ${res.students_written} hồ sơ sinh viên (đợt '${res.session}')!`
      );
      document.getElementById("batchReviewCard").classList.add("hidden");
      await reloadCurrentClass();
      await refreshClassList(state.currentClassId);
    } catch (err) {
      alert(err.message);
    }
  });

  // Import ZIP
  document.getElementById("formImportZip").addEventListener("submit", async (e) => {
    e.preventDefault();
    const f = document.getElementById("inpZipFile").files[0];
    if (!f) return;
    const fd = new FormData();
    fd.append("file", f);
    try {
      const res = await api(`/api/classes/${state.currentClassId}/import-zip`, {
        method: "POST",
        body: fd,
      });
      alert(`Đã nhập thành công ${res.files_imported} tệp của ${res.students_imported} sinh viên!`);
      e.target.reset();
      await reloadCurrentClass();
      await refreshClassList(state.currentClassId);
    } catch (err) {
      alert(err.message);
    }
  });

  // Import Folder
  document.getElementById("formImportFolder").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fp = document.getElementById("inpFolderPath").value.trim();
    if (!fp) return;
    try {
      const res = await api(`/api/classes/${state.currentClassId}/import-folder`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ folder_path: fp }),
      });
      alert(`Đã nhập thành công ${res.files_imported} tệp của ${res.students_imported} sinh viên!`);
      await reloadCurrentClass();
      await refreshClassList(state.currentClassId);
    } catch (err) {
      alert(err.message);
    }
  });

  // Chạy đối chiếu (hệ thống tự nhận diện loại đề: tự luận, trắc nghiệm hay kết hợp)
  document.getElementById("btnRunCheck").addEventListener("click", async () => {
    if (!state.currentClassId) return;
    try {
      const out = await api(`/api/classes/${state.currentClassId}/check`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: "auto" }),
      });
      pollJob(out.job_id, async () => {
        await reloadCurrentClass();
        await refreshClassList(state.currentClassId);
        switchTab("review");
      });
    } catch (err) {
      alert(err.message);
    }
  });

  // Bộ lọc KPI & Tìm kiếm
  document.querySelectorAll(".kpi-card").forEach((card) => {
    card.addEventListener("click", () => {
      state.filterMode = card.dataset.filter;
      document.querySelectorAll(".kpi-card").forEach((c) => c.classList.remove("active"));
      card.classList.add("active");
      renderStudentList();
    });
  });

  document.getElementById("inpSearchStudent").addEventListener("input", (e) => {
    state.searchQuery = e.target.value;
    renderStudentList();
  });

  // Phán quyết giảng viên
  document.querySelectorAll(".td-btn").forEach((btn) => {
    btn.addEventListener("click", () => saveReviewDecision(btn.dataset.dec));
  });
  document.getElementById("btnSaveNote").addEventListener("click", () => saveReviewDecision(null));

  // Side-by-side controls
  document.getElementById("selExamLeft").addEventListener("change", () => {
    state.leftPageIdx = 0;
    renderSideBySide();
  });
  document.getElementById("selExamRight").addEventListener("change", () => {
    state.rightPageIdx = 0;
    renderSideBySide();
  });
  document.getElementById("btnSwapSides").addEventListener("click", () => {
    const selL = document.getElementById("selExamLeft");
    const selR = document.getElementById("selExamRight");
    const tmp = selL.value;
    selL.value = selR.value;
    selR.value = tmp;
    const tp = state.leftPageIdx;
    state.leftPageIdx = state.rightPageIdx;
    state.rightPageIdx = tp;
    renderSideBySide();
  });

  document.querySelectorAll(".mode-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.viewMode = btn.dataset.vmode;
      document.querySelectorAll(".mode-pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderSideBySide();
    });
  });

  document.getElementById("rngZoom").addEventListener("input", (e) => {
    state.zoomPct = Number(e.target.value);
    document.getElementById("lblZoom").textContent = `${state.zoomPct}%`;
    document.querySelectorAll(".sbs-img").forEach((img) => {
      img.style.width = `${state.zoomPct}%`;
    });
  });

  // Điều hướng từng trang gốc
  document.getElementById("btnLeftPrev").addEventListener("click", () => {
    if (state.leftPageIdx > 0) {
      state.leftPageIdx--;
      renderSideBySide();
    }
  });
  document.getElementById("btnLeftNext").addEventListener("click", () => {
    if (state.leftPageIdx + 1 < state.leftTotalPages) {
      state.leftPageIdx++;
      renderSideBySide();
    }
  });
  document.getElementById("btnRightPrev").addEventListener("click", () => {
    if (state.rightPageIdx > 0) {
      state.rightPageIdx--;
      renderSideBySide();
    }
  });
  document.getElementById("btnRightNext").addEventListener("click", () => {
    if (state.rightPageIdx + 1 < state.rightTotalPages) {
      state.rightPageIdx++;
      renderSideBySide();
    }
  });

  // Lightbox đóng
  document.getElementById("btnCloseLightbox").addEventListener("click", () => {
    document.getElementById("modalLightbox").classList.add("hidden");
  });
  document.getElementById("modalLightbox").addEventListener("click", (e) => {
    if (e.target.id === "modalLightbox") {
      document.getElementById("modalLightbox").classList.add("hidden");
    }
  });

  // Phím tắt mũi tên Lên/Xuống lướt nhanh sinh viên ở Tab Duyệt
  document.addEventListener("keydown", (e) => {
    if (state.activeTab !== "review" || !state.resultsBundle) return;
    if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      const list = getFilteredStudents();
      const idx = list.findIndex((s) => s.mssv === state.selectedMssv);
      if (idx === -1) return;
      const nextIdx = e.key === "ArrowDown" ? Math.min(idx + 1, list.length - 1) : Math.max(idx - 1, 0);
      if (nextIdx !== idx) {
        e.preventDefault();
        selectStudent(list[nextIdx].mssv);
      }
    }
  });

  // Tải dữ liệu ban đầu sau khi đã gắn xong toàn bộ sự kiện nút bấm
  await loadSystemInfo();
  try {
    await refreshClassList();
  } catch (err) {
    console.error("Không tải được danh sách lớp:", err);
  }
});
