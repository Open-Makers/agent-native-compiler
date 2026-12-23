# Agent-Native Compiler

Projekt badawczo-rozwojowy (R&D) eksplorujący architekturę tworzenia oprogramowania w erze AI przez **wycięcie warstw abstrakcji zaprojektowanych wyłącznie dla człowieka** (plików tekstowych z kodem, składni, formatowania, parserów) przy zachowaniu pełnego bezpieczeństwa pamięci, deterministycznej generacji kodu maszynowego oraz realnej kontroli człowieka nad działaniem systemu.

---

## 1. Problem i główna teza

Tradycyjny łańcuch wytwarzania oprogramowania (`pliki .txt/.rs/.ts` → `lexer/parser` → `AST` → `IR` → `kod maszynowy`) istnieje dlatego, że człowiek myśli i edytuje kod linijka po linijce. Dla agenta AI warstwa tekstowa jest sztucznym wąskim gardłem: marnuje tokeny na składnię, nawiasy, importy i formatowanie.

Z drugiej strony bezpośrednie generowanie surowych binarek przez model AI i trzymanie obok opisów w `.md` prowadzi do:
- **rozjazdu źródła prawdy (drift)** — dokumentacja `.md` przestaje odpowiadać temu, co faktycznie wykonuje binarka,
- **braku przenośności i deterministycznej optymalizacji** — alokacja rejestrów, instrukcje SIMD i dobór instrukcji pod konkretny CPU (`x86_64`, `ARM64`) to zadania dla algorytmów grafowych, nie probabilistycznego modelu,
- **utraty audytowalności** — człowiek nie ma jak zweryfikować zmiany w surowym ciągu bajtów.

**Teza projektu:** Źródłem prawdy nie powinien być ani plik tekstowy z kodem, ani surowy plik wykonywalny, lecz **silnie typowany graf IR (Intermediate Representation)** mutowany bezpośrednio przez agenta AI przez strukturalne API, weryfikowany twardymi bramkami pamięci w stylu Rusta i kompilowany w locie (JIT/AOT) przez deterministyczny backend.

---

## 2. Co wycinamy, a co zostaje

| Warstwa | W klasycznym podejściu | W Agent-Native Compiler |
|---|---|---|
| **Kod źródłowy w plikach tekstowych** | Główny artefakt (`.rs`, `.go`, `.ts`) | **Wycięte** — brak składni, formatowania, linterów stylu i systemu importów plikowych |
| **Frontend kompilatora (lexer, parser, AST)** | Parsuje tekst przy każdym buildzie | **Wycięte** — agent operuje od razu na typowanych węzłach grafu przez API |
| **Źródło prawdy (Source of Truth)** | Drzewo plików w repozytorium | **Typowany graf IR** (wersjonowany strukturalnie jako graf węzłów i krawędzi) |
| **Bezpieczeństwo pamięci i typów** | Sprawdzane przy kompilacji pliku | **Bramka MIR / Polonius** działająca w mikrosekundach na każdej mutacji grafu |
| **Backend i kod maszynowy** | Kompilator (LLVM / Cranelift) | **Zostaje (Cranelift dla JIT, LLVM dla AOT)** — deterministyczna optymalizacja i generacja kodu maszynowego |
| **Dokumentacja / podgląd kodu** | Ręcznie pisane komentarze i `.md` | **Deterministyczna projekcja (Read-Only)** generowana na żądanie wprost z grafu IR |

---

## 3. Architektura systemu

```text
                       WARSTWA CZŁOWIEKA (Intencja i Kontrola)
  ┌─────────────────────────┐   ┌──────────────────────────┐   ┌─────────────────────────┐
  │ 1. Intencja + Kontrakty │   │ 2. Manifest Uprawnień    │   │ 3. Review: Projekcja    │
  │    (co ma robić + testy)│   │    (sieć, pliki, limity) │   │    z IR + BehavioralDiff│
  └────────────┬────────────┘   └────────────┬─────────────┘   └────────────▲────────────┘
               │                             │                              │
               ▼                             │                     (deterministyczny
      ┌─────────────────┐                    │                      render na żądanie)
      │    AGENT AI     │◄──────────────┐    │                              │
      └────────┬────────┘               │    │                              │
               │ (mutacje API,          │    │                              │
               │  zero plików .txt,     │    │                              │
               │  zero składni)         │    │                              │
               ▼                        │    │                              │
  ┌─────────────────────────────────┐   │    │                              │
  │    SILNIE TYPOWANY GRAF IR      │───┼────┼──────────────────────────────┘
  │  (Źródło prawdy: bloki CFG,     │   │    │
  │   węzły SSA, typy, ownership)   │   │    │
  └────────────────┬────────────────┘   │    │
                   │                    │    │
                   ▼                    │    │
  ┌─────────────────────────────────┐   │    │
  │ BRAMKA BEZPIECZEŃSTWA (styl MIR)│───┘    │
  │ • Ownership & Move Semantics    │ błędy  │
  │ • Borrow Checker (Polonius)     │ w µs   │
  │ • Lifetimes na krawędziach CFG  │        │
  │ • Zakaz unsafe / raw pointers   │        │
  └────────────────┬────────────────┘        │
                   │ (tylko poprawny graf)   │
                   ▼                         │
  ┌─────────────────────────────────┐        │
  │  BACKEND (Cranelift JIT / LLVM) │        │
  │  (optymalizacja, SIMD, rejestry)│        │
  └────────────────┬────────────────┘        │
                   │ (kod maszynowy w RAM)   │
                   ▼                         ▼
  ┌────────────────────────────────────────────────────────┐
  │         SANDBOX WYKONAWCZY (Capability Runtime)        │
  │  Weryfikuje manifest uprawnień + odpala Fuzzer / Testy │
  └────────────────────────────────────────────────────────┘
```

---

## 4. Reprezentacja IR i bramki bezpieczeństwa pamięci z Rusta

Zwykły, niskopoziomowy IR (np. czysty LLVM IR) operuje na surowych wskaźnikach i nie zna pojęcia właściciela pamięci — w klasycznym kompilatorze Rusta (`rustc`) reguły pamięci są weryfikowane wyżej, na warstwie **MIR (Mid-level IR)**, a dopiero potem wymazywane przy zejściu do LLVM.

Dlatego graf budowany przez agenta w tym projekcie odpowiada poziomowi **typowanego MIR + Polonius**:

### Struktura grafu IR (Control-Flow Graph + SSA)
Program jest grafem bloków podstawowych (Basic Blocks) połączonych krawędziami przepływu sterowania, wewnątrz których wartości są przypisywane dokładnie raz (SSA — *Static Single Assignment*):

```text
         [ Wejście: user_id: u64, kwota: Decimal ]
                             │
                             ▼
                ┌─────────────────────────┐
                │  BLOCK 0 (entry)        │
                │  %1 = db_get(user_id)   │  (pożyczka tylko do odczytu: &User)
                │  %2 = gt(%1.saldo,kwota)│
                │  br %2, BLOCK_1, BLOCK_2│
                └─────┬─────────────┬─────┘
             prawda   │             │   fałsz
          ┌───────────┘             └───────────┐
          ▼                                     ▼
┌──────────────────────┐              ┌──────────────────────┐
│  BLOCK 1 (then)      │              │  BLOCK 2 (else)      │
│  %3 = sub(%1.saldo,  │              │  %4 = err(BrakSrodkow│
│           kwota)     │              │  jmp BLOCK_3         │
│  %5 = ok(%3)         │              └──────────┬───────────┘
│  jmp BLOCK_3         │                         │
└─────────┬────────────┘                         │
          └──────────────┐         ┌─────────────┘
                         ▼         ▼
                ┌─────────────────────────┐
                │  BLOCK 3 (exit)         │
                │  %wynik = phi(%5, %4)   │
                │  drop(%1)               │  (deterministyczne zwolnienie zasobu)
                │  ret %wynik             │
                └─────────────────────────┘
```

### Pięć twardych bramek weryfikatora (przed kompilacją do kodu maszynowego)
1. **Ownership & Move Semantics** — każdy zasób w grafie ma w danym punkcie dokładnie jednego właściciela. Próba użycia węzła po przekazaniu własności (`move`) jest odrzucana przez weryfikator.
2. **Borrow Checker (`&T` vs `&mut T`)** — dopuszczalny jest albo wielokrotny odczyt współdzielony, albo pojedyncza mutowalna pożyczka. Eliminuje to data race'y i nielegalne mutacje współdzielonego stanu.
3. **Lifetimes jako zasięgi na grafie (styl Polonius)** — czas życia pożyczki wynika bezpośrednio z osiągalności na krawędziach CFG; żadna referencja nie może przeżyć swojego właściciela na żadnej ścieżce wykonania.
4. **Deterministyczny `Drop` (brak Garbage Collectora)** — kompilator automatycznie wstrzykuje instrukcje zwalniania pamięci dokładnie na końcu zakresu życia wartości, dając wydajność C/Rusta bez pauz GC.
5. **Całkowity zakaz `unsafe` w API agenta** — agent nie ma dostępu do surowych wskaźników ani ręcznego zarządzania pamięcią. Wszystkie operacje I/O odbywają się wyłącznie przez typowane uchwyty dostarczane przez hosta (runtime).

Dzięki temu pętla naprawcza agenta (*Verifier-in-the-loop*) działa w mikrosekundach na konkretnych ID węzłów i krawędzi, zamiast parsować komunikaty błędów z plików tekstowych.

---

## 5. Jak człowiek zachowuje kontrolę i robi review?

Skoro nie istnieją pliki źródłowe pisane pod człowieka, kontrola i code review przenoszą się na trzy deterministyczne filary, których AI nie może sfałszować:

1. **Manifest uprawnień (Capability-Based Sandbox w stylu WASI)**
   Człowiek zatwierdza prosty, deklaratywny manifest określający fizyczne granice modułu (np. dozwolone hosty sieciowe, brak dostępu do systemu plików, wybrane tabele DB w trybie read-only, limit RAM i czasu CPU). Nawet błędna lub złośliwa logika w grafie IR nie jest w stanie wykonać operacji spoza manifestu.

2. **Kontrakty, Property-Based Fuzzing i Behavioral Diff**
   - Człowiek definiuje niezmienniki biznesowe (np. *suma sald przed i po transakcji jest stała*, *funkcja nigdy nie panikuje*).
   - Przy każdej zmianie grafu fuzzer automatycznie wykonuje tysiące losowych scenariuszy na skompilowanym w pamięci kodzie maszynowym.
   - Zamiast czytać diff tekstowy na setkach linii kodu, człowiek przegląda **Behavioral Diff**: zmianę zachowania na przypadkach brzegowych, zmianę uprawnień oraz deltę czasu wykonania i alokacji pamięci.

3. **Deterministyczna projekcja tylko do odczytu (Read-Only Projection)**
   Nie utrzymujemy ręcznych ani generowanych przez LLM plików `.md` opisujących jak działa kod. Zamiast tego narzędzie inspekcji **deterministycznie renderuje z samego grafu IR** widok dla człowieka (pseudokod wysokiego poziomu, graf CFG, ścieżkę przepływu wrażliwych danych). Projekcja nie może kłamać, bo jest bezpośrednią funkcją aktualnego grafu wykonywanego przez backend.

---

## 6. Plan pierwszego Proof of Concept (PoC)

Minimalny zakres pierwszego działającego prototypu (w Rust):
- [ ] Minimalny model danych grafu IR w pamięci (funkcje, bloki CFG, instrukcje SSA, typy wartościowe i referencyjne).
- [ ] Weryfikator reguł ownership / borrow na grafie CFG zwracający strukturalne błędy (ID bloku/instrukcji + przyczyna naruszenia).
- [ ] Backend obniżający zweryfikowany graf IR do **Cranelift** (`cranelift-jit`) i wykonujący kod natywny bezpośrednio w pamięci.
- [ ] Prosty host udostępniający wyłącznie jawnie przekazane capabilities (brak domyślnego dostępu do I/O).
- [ ] Deterministyczny renderer grafu IR do czytelnego widoku tekstowego / grafowego (Read-Only Projection) oraz prosty runner testów własnościowych (Behavioral Check).
