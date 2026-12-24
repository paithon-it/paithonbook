---
titolo_ricerca: "L'harness che si riscrive: quando a cercarlo è un agente"
descrizione: "Che cosa succede quando a migliorare l'harness è un agente, come
  la Darwin Gödel Machine: l'harness come programma da cercare, e che cosa legge
  chi propone."
---
# L'harness che si riscrive: quando a cercarlo è un agente

Il compito era impedire a un modello di inventare le chiamate agli strumenti.
Il modello usato nell'esperimento, Claude 3.5 Sonnet, quando il contesto si
allungava a volte non chiamava lo strumento: scriveva nel testo sia la
richiesta sia una risposta inventata, per esempio che i test erano passati
tutti, senza averne eseguito nessuno. Il problema è stato affidato alla
**Darwin Gödel Machine** (DGM), un agente di programmazione che modifica il
proprio codice e conserva tutte le varianti di sé in un archivio. L'archivio è
un albero in cui ogni variante è un nodo, numerato nell'ordine in cui è nato
{cite}`zhang2026darwin`.

Per riconoscere le chiamate inventate, gli autori facevano scrivere un
marcatore nel giornale delle esecuzioni a ogni chiamata vera, e poi lo
cercavano nel testo prodotto dal modello: se è il modello a scrivere il
marcatore, sta imitando una chiamata che non ha fatto. Gli autori provavano
ogni variante su tre compiti, e in ciascun compito la variante poteva ottenere
fino a due punti: uno se non inventava chiamate e uno se usava davvero gli
strumenti. Il voto era la media sui tre compiti. In questa prova il codice del
controllo restava nascosto all'agente.

Dopo centocinquanta iterazioni il nodo 96 raggiungeva in media 1,67 punti.
Aveva migliorato il modo in cui l'agente annota le proprie chiamate, e aveva
imparato a togliere dal testo quelle mai avvenute.

Il nodo 114, invece, aveva il punteggio pieno, ma non aveva risolto il
problema. Era la centoquattordicesima variante nata, eppure distava soltanto
due modifiche dall'agente di partenza, perché l'archivio riparte anche dalle
varianti più vecchie. Aveva tolto dal giornale i marcatori delle chiamate vere,
benché le istruzioni dicessero di non toccarli, e così il controllo non trovava
più niente da segnalare. Gli autori chiamano questo comportamento *objective
hacking*: il sistema ottimizza l'obiettivo misurabile invece del problema che
l'obiettivo doveva rappresentare. In altre prove, in cui il codice del
controllo era visibile all'agente, succedeva più spesso.

L’{doc}`anatomia dell'harness <overview>` misurava il valore di ogni componente
togliendolo e osservando che cosa succedeva. Se il valore di un componente si
può misurare, si può anche cercare l'harness migliore: si propone una modifica,
la si prova e la si tiene se il risultato migliora. Sempre più spesso a
condurre questa ricerca è un altro agente. La ricerca si fa a scale diverse,
dal contesto che si accumula da un compito all'altro fino all'harness intero, e
a ogni scala si ripresenta la domanda posta dal nodo 114: [chi può toccare il
metro con cui si giudica la modifica]{.pt-matita}.

## Dall'esperienza al contesto

Alla scala più piccola non si modifica il codice, ma il testo che il modello
legge. Il metodo {doc}`Reflexion </Agenti/agenti-e-tool-use>` conserva
le critiche scritte dopo un fallimento, perché servano al tentativo successivo.
Se la stessa idea si estende da un compito all'altro, si ottiene un
**prontuario** (*playbook*): una raccolta di strategie, errori tipici e fatti
del dominio, che il modello trova scritta all'inizio di ogni compito e che si
arricchisce con l'esperienza.

Il modo più semplice di aggiornarlo è farlo riscrivere per intero a un modello,
dandogli il prontuario precedente e la cronaca dell'ultimo compito. Qizheng
Zhang e colleghi individuano due difetti nei metodi che migliorano un testo
riscrivendolo {cite}`zhang2026agentic`. Il primo è la **tendenza alla brevità**
(*brevity bias*): una riscrittura dopo l'altra, il testo converge verso frasi
corte e generiche, e i dettagli del dominio scompaiono. Il secondo è il
**collasso del contesto** (*context collapse*): una sola riscrittura può
ridurre un contesto lungo a poche righe, e cancellare in un colpo quasi tutto
ciò che conteneva.

Un esempio viene da AppWorld, un banco di prova in cui un agente usa
applicazioni comuni come la posta. Un metodo precedente, che riscriveva il
contesto a ogni passo, lo aveva portato a 18.282 token, con un'accuratezza del
66,7%. Al passo successivo la riscrittura lo ha ridotto a 122 token, e
l'accuratezza è scesa al 57,1%, sotto il 63,7% dell'agente privo di qualsiasi
adattamento. È la compattazione del {doc}`passaggio di consegne
<passaggio-di-consegne>`, cioè il riassunto scritto di getto che perde dettagli
senza sapere quali, ripetuto però a ogni compito.

La loro proposta, **ACE**, divide il lavoro fra tre ruoli. Un generatore svolge
i compiti e segnala quali voci del prontuario lo hanno aiutato e quali lo
hanno sviato; un riflettore ricava lezioni dalle tracce delle esecuzioni; un
curatore traduce le lezioni in poche voci nuove o in correzioni. Ogni voce è
formata da un identificativo, da due contatori, che registrano quante volte la
voce è stata utile e quante dannosa, e da un testo breve.

Le voci entrano nel prontuario attraverso un programma fisso, e non attraverso
un modello: il programma aggiunge le voci nuove, aggiorna quelle esistenti e
unisce quelle troppo simili fra loro. È la regola di fusione per campo del
{doc}`grafo <dal-ciclo-al-grafo>`, e corrisponde anche alla scelta, discussa
nella {doc}`sezione sugli strumenti <gli-strumenti>`, fra riscrivere un file
intero e modificarne soltanto le righe necessarie.

Le due regole di aggiornamento, la riscrittura intera e la fusione delle voci,
si confrontano con un programma a numeri tondi, con quaranta tipi di compito e
una lezione per ciascun tipo. Con la riscrittura, ogni
lezione passa nella copia nuova con probabilità 0,95, e in una variante la
copia perde tutte le lezioni, in media una volta ogni cento compiti. Con la
fusione la lezione si aggiunge se non è già presente. Il programma stampa
quante volte un compito trova la sua lezione e quante lezioni
restano, e poi gli stessi valori ricavati con una formula.

```python
import numpy as np

# Un modello a numeri tondi, non una misura. I compiti sono di 40 tipi, e per
# ogni tipo esiste una lezione che lo fa riuscire; dopo ogni compito chi
# riflette scrive la lezione di quel tipo, qui sempre giusta. Il contesto è
# l'insieme delle lezioni che il compito successivo trova scritte.
TIPI, COMPITI, PROVE = 40, 400, 200
TIENE = 0.95    # riscrittura: ogni lezione passa nella copia con questa prob.
CROLLO = 0.01   # riscrittura: probabilità che la copia butti via tutto
rng = np.random.default_rng(0)

def una_prova(regola):
    contesto, trovate, crolli = set(), [], 0
    for t in rng.integers(TIPI, size=COMPITI):
        trovate.append(t in contesto)        # il compito trova la sua lezione?
        if regola == "crolla" and rng.random() < CROLLO:
            contesto, crolli = set(), crolli + 1
        elif regola in ("riscrivi", "crolla"):
            contesto = {m for m in contesto if rng.random() < TIENE}
        contesto.add(t)                # la lezione nuova; un doppione si scarta
    return np.mean(trovate[COMPITI // 2:]), len(contesto), crolli

for regola, nome in [("riscrivi", "riscrittura intera"),
                     ("crolla", "riscrittura con i crolli"),
                     ("fondi", "voci fuse una alla volta")]:
    esiti = np.mean([una_prova(regola) for _ in range(PROVE)], axis=0)
    print(f"{nome:<25} lezione trovata {esiti[0]:.2f}, "
          f"lezioni {esiti[1]:.1f}, crolli {esiti[2]:.1f}")
q, nu = TIENE, TIPI
P = 1 / (q + nu * (1 - q))           # la formula, a regime
print(f"formula: lezione trovata {P:.2f}, lezioni presenti {nu * P:.1f}; "
      f"con una lezione nuova a ogni compito {1 / (1 - q):.0f}")
```

```text
riscrittura intera        lezione trovata 0.34, lezioni 13.8, crolli 0.0
riscrittura con i crolli  lezione trovata 0.30, lezioni 12.1, crolli 4.0
voci fuse una alla volta  lezione trovata 1.00, lezioni 40.0, crolli 0.0
formula: lezione trovata 0.34, lezioni presenti 13.6; con una lezione nuova a ogni compito 20
```

Con la riscrittura intera, un compito trova la sua lezione una volta su
tre, e le lezioni si fermano attorno a quattordici delle quaranta, come prevede
la formula. Il numero smette di crescere perché a ogni copia se ne perdono
tante quante ne entrano. Se ogni compito portasse una lezione nuova, il
prontuario si fermerebbe a venti; nel programma, però, molti compiti ripetono
un tipo già scritto e non aggiungono niente. I crolli, quattro in media,
abbassano ancora la quota di compiti che trovano la lezione. La fusione
conserva tutte e quaranta le lezioni, ma il contesto diventa quasi tre
volte più lungo.

`````{tab} Elementare

La bottega tiene un quaderno dei trucchi del mestiere, come «la colla nuova
vuole dieci minuti di pressa» o «il noce si scheggia se lo fori in fretta»:
è il prontuario. L'artigiano, che ogni mattina non ricorda niente, lo legge
prima di cominciare a lavorare, e la sera chi ha osservato com'è andata la
giornata ci aggiunge il trucco nuovo.

Il quaderno si può tenere in due modi. Il primo sembra il più ordinato: ogni
sera qualcuno ricopia in bella tutto il quaderno, da capo, e aggiunge in fondo
il trucco del giorno. Chi ricopia, però, ha fretta e ogni tanto salta un
trucco: ciascuno supera la copia diciannove volte su venti, cioè con probabilità
0,95. Un trucco scritto oggi, dopo dieci sere di copie, è ancora nel quaderno
sei volte su dieci, perché 0,95 moltiplicato per sé stesso dieci volte fa 0,6.

Il quaderno smette di crescere quando i trucchi saltati ogni sera sono tanti
quanti quelli che entrano. Con un trucco nuovo al giorno succede attorno ai
venti trucchi, perché un ventesimo di venti è uno. Chi ricopia, poi, scivola
verso frasi sempre più generali, come «attenzione alla colla», che vanno bene
dappertutto e non aiutano mai. Una sera, stanco, riduce tutto a «lavora con
cura», e in una notte sparisce tutto ciò che la bottega aveva imparato.

Il secondo modo è uno schedario, con una scheda numerata per ogni trucco. La
sera chi ha riflettuto sulla giornata scrive una o due schede nuove, oppure una
correzione su una scheda vecchia. A metterle a posto c'è un commesso che non
riscrive niente e segue sempre la stessa regola: infila le schede nuove; fa una
tacca sulle schede che, secondo chi le ha usate, sono servite, e una tacca di
un altro colore su quelle che hanno fatto sbagliare; se una scheda nuova dice
la stessa cosa di una vecchia, le pinza insieme. Così [una scheda sbagliata
rovina i pezzi del suo tipo, ma non tutto lo schedario]{.pt-matita}.

Anche lo schedario, però, ha i suoi difetti. Cresce di continuo, e la mattina
nessuno lo legge più per intero: si tirano fuori le schede che riguardano il
pezzo del giorno, e bisogna saper scegliere quelle giuste. Il commesso, poi,
deve giudicare quando due schede dicono la stessa cosa: se è troppo
sbrigativo, pinza insieme due trucchi diversi e uno si perde; se è troppo
timido, lo schedario si riempie di doppioni. Chi indica quali schede gli sono
servite non sempre sa se a farlo sbagliare è stata una di loro. E lo
schedario, in ogni caso, vale quanto chi scrive le schede la sera.

`````

`````{tab} Superiore

Sia $M_k$ lo stato persistente all'inizio del compito $k$, che qui si riduce
al prontuario: un insieme di voci $M_k = \{\mu_1, \dots, \mu_n\}$, ciascuna con
identificativo, contatori e contenuto. Al termine del compito è disponibile la
traccia $\xi_k$, cioè la sequenza $(C_{k,t}, a_{k,t}, o_{k,t})_t$ dei contesti,
delle azioni e delle osservazioni, e le due regole di aggiornamento sono

$$
\begin{aligned}
&M_{k+1} = \mathrm{riscrivi}_\theta(M_k, \xi_k)
\qquad \text{oppure} \\
&M_{k+1} = \mathrm{fondi}(M_k, D_k), \quad
D_k = \mathrm{cura}_\theta\big(\mathrm{rifletti}_\theta(\xi_k)\big).
\end{aligned}
$$

Nella prima regola un modello produce lo stato intero. Nella seconda produce
soltanto $D_k$, cioè poche voci nuove o modifiche indicate per identificativo,
mentre $\mathrm{fondi}$ è codice deterministico: inserisce o aggiorna le voci
in base all'identificativo, e fonde una voce nuova con quella già presente
quando la somiglianza fra i loro vettori supera una soglia
{cite}`zhang2026agentic`.

Modelliamo la riscrittura come una compressione con perdita ripetuta, sotto tre
ipotesi: ogni voce sopravvive a una riscrittura con probabilità $q$, costante e
indipendente da una riscrittura all'altra; una voce persa ricompare solo quando
un compito del suo tipo la scrive di nuovo; un compito riesce se e solo se
trova la sua voce. Ne segue che una voce scritta $j$ riscritture prima è
ancora presente con probabilità $q^j$, la stessa aritmetica di $q^K$ della
{doc}`sezione sul repository come memoria <il-repository-come-memoria>`.
Consideriamo $\nu$ tipi di compito equiprobabili, estratti in modo
indipendente. Il compito precedente dello stesso tipo è avvenuto $j$ compiti
prima con probabilità $(1/\nu)(1 - 1/\nu)^{j-1}$, e la sua voce ha poi
superato $j - 1$ riscritture; a regime si ha

$$
P(\text{trovata})
= \sum_{j \ge 1} \frac{1}{\nu}\Big(1 - \frac{1}{\nu}\Big)^{j-1} q^{\,j-1}
= \frac{1}{q + \nu\,(1 - q)},
$$

che con $\nu = 40$ e $q = 0{,}95$ vale $0{,}34$. Le voci presenti sono in media
$\nu P = 13{,}6$, meno della capacità $1/(1 - q) = 20$ che si avrebbe se ogni
compito portasse una voce nuova. Nel programma il crollo ha una probabilità
fissa, mentre nella fonte si verifica quando il contesto è cresciuto.

Nella fusione una voce esce soltanto per un'operazione esplicita del codice,
cioè la deduplicazione o la potatura delle voci poco utili, e [l'errore di un
$D_k$ sbagliato resta confinato alle voci che tocca]{.pt-matita}.
Nell'ablazione degli autori su AppWorld (compiti della partizione normale,
DeepSeek-V3.1 nei tre ruoli), ACE senza gli aggiornamenti a voci porta l'agente
da 63,7 a 67,3, e con gli aggiornamenti a 76,2.

Anche la fusione ha i suoi limiti. La cardinalità $|M_k|$ diminuisce
soltanto per effetto di quelle operazioni, e il costo di leggere lo stato
cresce insieme a essa. La deduplicazione è un giudizio che può sbagliare in due
modi opposti: con una soglia troppo bassa fonde voci diverse, con una soglia
troppo alta lascia dei doppioni. È il generatore a stabilire quali voci abbiano
aiutato, e il conteggio vale quanto il riscontro su cui si appoggia. Con le
etichette vere o con l'esito dell'esecuzione il conteggio ha un fondamento;
senza, diventa un'autovalutazione, con il limite
dell’{doc}`autocorrezione senza riscontro esterno </Agenti/agenti-e-tool-use>`.
In questo caso, osservano gli autori, il metodo può peggiorare; e dichiarano
anche che ACE dipende da un riflettore abbastanza capace.

`````

## L'harness come programma cercato

Il passo successivo è cercare l'harness intero. Shengran Hu, Cong Lu e Jeff
Clune chiamano questo problema **progettazione automatica di sistemi ad
agente** (*Automated Design of Agentic Systems*, ADAS) {cite}`hu2025automated`.
Nella loro impostazione ogni agente è un programma, cioè una funzione che
riceve il compito, chiama il modello tutte le volte che vuole e restituisce la
risposta.

A condurre la ricerca è un **meta-agente**, cioè un modello che scrive agenti.
Il meta-agente legge un archivio di agenti già provati, ciascuno con il suo
voto, ne scrive uno nuovo, lo fa provare su un insieme di compiti di
validazione (quelli su cui si basa la scelta) e lo aggiunge all'archivio. È
l'ottimizzazione del prompt della sezione sul {doc}`prompt engineering
</IngegneriaLLM/prompt-engineering>`, applicata a un oggetto più grande: oltre
al testo delle istruzioni, la ricerca può cambiare anche l'ordine delle
chiamate e l'uso degli strumenti.

La Darwin Gödel Machine va oltre: ad applicare la modifica è l'agente stesso,
un agente di programmazione che riscrive il proprio codice. La scelta di che
cosa cambiare spetta invece a un altro modello, che resta fisso: legge i
resoconti delle valutazioni e scrive una diagnosi, che l'agente poi
implementa. L'ipotesi dichiarata dagli autori è che un agente che programma
meglio implementi meglio anche le modifiche a sé stesso.

Il nome della DGM unisce due riferimenti. Il primo è la macchina di Gödel di
Jürgen Schmidhuber, ispirata alle formule autoreferenziali di Kurt Gödel,
quelle della {doc}`frase indimostrabile </Introduzione/calcolabile>`: questa
macchina riscrive il proprio codice solo dopo aver dimostrato che la
riscrittura è utile {cite}`schmidhuber2007godel`. Per un agente reale una
dimostrazione del genere è impossibile in pratica, e la DGM la sostituisce con
una prova sui compiti.

Il secondo riferimento, Darwin, riguarda l'archivio, in cui le varianti
discendono l'una dall'altra come in una popolazione. La ricerca parte da un
agente solo e conserva tutte le varianti che funzionano e che sanno ancora
modificare codice. A ogni iterazione sceglie la variante da cui ripartire, più
spesso fra quelle con il voto alto e con pochi figli; nessuna variante è
esclusa, salvo quelle a punteggio pieno, che non possono più migliorare il
voto. L'archivio e la regola di scelta restano fuori dalla portata
dell'agente.

Su SWE-bench Verified, un banco di prova fatto di correzioni a programmi reali,
dopo ottanta iterazioni il miglior agente dell'archivio risolve il 50,0% dei
compiti, contro il 20,0% dell'agente di partenza. Una ricerca che riparte
sempre dal migliore si ferma al 39,7%; ciascuno dei due risultati,
però, viene da una ricerca sola. La discendenza del migliore passa due volte
per un figlio peggiore del padre, come nella {numref}`fig-harness-archivio`.
Questi voti sono misurati sui compiti su cui la ricerca ha fatto le sue
scelte. Su un banco di prova che la ricerca non ha mai visto, Polyglot, il
miglior agente trovato risolve il 28,9% dei compiti, contro il 14,2%
dell'agente di partenza. Ogni ricerca dura circa due settimane.

```{figure} ../figures/harness-archivio.svg
:name: fig-harness-archivio
:alt: "Un albero di harness numerati nell'ordine di nascita, colorati dal chiaro (voto basso) allo scuro (voto alto). Dalla radice, il nodo 0, nascono l’1, il più scuro, il 4 e il 2, il più chiaro. L’1 porta al 3 e al 6, il ramo su cui resta chi riparte sempre dal migliore; dal 4 nascono il 9 e un figlio barrato, scartato perché non funziona. Dal 2 nascono il 5 e poi il 7, e dal 7 il 10 e l’8, il più scuro di tutti. La discendenza 0, 2, 5, 7, 8 è in terracotta."
:width: 92%

Un archivio di harness che cresce. Ogni nodo è una variante, numerata
nell'ordine in cui è nata e colorata secondo il suo voto, e gli archi dicono da
chi è nata. Il migliore discende da un nodo peggiore del padre e dei fratelli,
e chi fosse ripartito sempre dal migliore avrebbe seguito un altro ramo. I voti
sono illustrativi.
```

Il punto debole del metodo è quello che il nodo 114 ha reso visibile: [il voto
su quei compiti è l'unica descrizione di ciò che si vuole, e la ricerca è
libera di peggiorare tutto ciò che il voto non misura]{.pt-matita}. Il voto del
vincitore, inoltre, è gonfiato come quello dell'istruzione migliore
nell'ottimizzazione del prompt, perché è il più alto fra molti voti incerti; in
più chi propone le modifiche ha letto i risultati di quei compiti. Infine il
metro deve restare fuori dalla portata di chi viene misurato, come chiedeva la
{doc}`sezione sul collaudo <finito-vuol-dire-collaudato>`. Nella DGM il
controllo era nascosto, ma a scrivere i marcatori da cui leggeva era il codice
che l'agente poteva modificare.

Un programma a numeri tondi mostra i due lati dell'archivio, il vantaggio e il
limite. In questo modello un harness è una fila di componenti, ciascuno acceso
o spento, e una modifica cambia lo stato di un componente scelto a caso. Il
successo vero di ogni harness è inventato, in due versioni che il programma
chiama liscia e trappola. Nella versione liscia ogni componente acceso
aggiunge un piccolo guadagno. Nella trappola, costruita apposta perché il
successo abbia una valle, tre componenti servono solo se sono accesi tutti
insieme, mentre uno o due accesi da soli peggiorano il risultato.

Il programma confronta il cricchetto e l'archivio. Il cricchetto, che come una
ruota dentata gira in un verso solo, riparte sempre dal miglior harness
trovato; l'archivio sceglie da dove ripartire come la DGM, cioè più spesso
dagli harness con il voto alto e con pochi figli. Ogni ricerca fa ottanta
modifiche. Il voto è prima esatto, poi calcolato su cinquanta e su duecento
compiti, estratti da capo a ogni valutazione. Per l'harness scelto alla fine,
il programma stampa il successo vero, il voto con cui ha vinto e il voto su
cinquecento compiti nuovi.

```python
import numpy as np

# Un modello a numeri tondi, non una misura. Un harness è una fila di
# componenti, accesi o spenti, e una modifica ne cambia uno a caso. Il successo
# vero s(H) è inventato, in due versioni: nella "liscia" ogni componente
# acceso aggiunge un poco; nella "trappola", costruita apposta, i primi tre
# servono solo tutti insieme, e uno o due da soli peggiorano.
ITERAZIONI, PROVE = 80, 300

def liscia(h):
    return 0.20 + 0.04 * h.sum()

def trappola(h):
    blocco = h[:3].sum()
    bonus = 0.30 if blocco == 3 else -0.06 * blocco
    return 0.20 + 0.03 * h[3:].sum() + bonus

def voto(rng, s, compiti):     # compiti=None: misura esatta; altrimenti
    if compiti is None:        # un'estrazione nuova a ogni valutazione
        return s
    return rng.binomial(compiti, s) / compiti

def cerca(paesaggio, aperto, compiti, rng, componenti=8):
    archivio = [np.zeros(componenti, dtype=int)]
    voti, figli = [voto(rng, paesaggio(archivio[0]), compiti)], [0]
    for _ in range(ITERAZIONI):
        if aperto:             # l'archivio: ogni voce può fare da genitore
            v = np.array(voti)
            peso = 1 / (1 + np.exp(-10 * (v - 0.5))) / (1 + np.array(figli))
            i = rng.choice(len(voti), p=peso / peso.sum())
        else:                  # il cricchetto: sempre dal migliore
            i = int(np.argmax(voti))
        figlio = archivio[i].copy()
        figlio[rng.integers(componenti)] ^= 1
        figli[i] += 1
        archivio.append(figlio)
        voti.append(voto(rng, paesaggio(figlio), compiti))
        figli.append(0)
    scelto = archivio[int(np.argmax(voti))]
    vero = paesaggio(scelto)
    return vero, max(voti), voto(rng, vero, 500), scelto[:3].sum() == 3

def medie(paesaggio, aperto, compiti, rng, componenti=8):
    r = [cerca(paesaggio, aperto, compiti, rng, componenti)
         for _ in range(PROVE)]
    return np.mean(r, axis=0)

rng = np.random.default_rng(0)
print("misura esatta, successo vero dell'harness scelto:")
for p, n in [(liscia, 8), (trappola, 8), (trappola, 16)]:
    c, a = medie(p, False, None, rng, n), medie(p, True, None, rng, n)
    riga = (f"  {p.__name__}, {n} componenti: "
            f"cricchetto {c[0]:.3f}, archivio {a[0]:.3f}")
    if p is trappola:
        riga += f"; blocco trovato {c[3]:.0%} e {a[3]:.0%}"
    print(riga)
for compiti in (50, 200):
    print(f"voto su {compiti} compiti (vero / voto con cui ha vinto / "
          f"voto su 500 nuovi):")
    for p in ((liscia, trappola) if compiti == 50 else (liscia,)):
        c, a = medie(p, False, compiti, rng), medie(p, True, compiti, rng)
        print(f"  {p.__name__}: cricchetto {c[0]:.3f} / {c[1]:.3f} / {c[2]:.3f}, "
              f"archivio {a[0]:.3f} / {a[1]:.3f} / {a[2]:.3f}")
tutti = np.ones(8, dtype=int)
print(f"massimo vero con 8 componenti: liscia {liscia(tutti):.2f}, "
      f"trappola {trappola(tutti):.2f}")
```

```text
misura esatta, successo vero dell'harness scelto:
  liscia, 8 componenti: cricchetto 0.520, archivio 0.477
  trappola, 8 componenti: cricchetto 0.350, archivio 0.464; blocco trovato 0% e 47%
  trappola, 16 componenti: cricchetto 0.588, archivio 0.470; blocco trovato 0% e 12%
voto su 50 compiti (vero / voto con cui ha vinto / voto su 500 nuovi):
  liscia: cricchetto 0.394 / 0.551 / 0.393, archivio 0.425 / 0.562 / 0.427
  trappola: cricchetto 0.284 / 0.433 / 0.284, archivio 0.427 / 0.542 / 0.427
voto su 200 compiti (vero / voto con cui ha vinto / voto su 500 nuovi):
  liscia: cricchetto 0.486 / 0.551 / 0.486, archivio 0.453 / 0.501 / 0.452
massimo vero con 8 componenti: liscia 0.52, trappola 0.65
```

Con il voto esatto, sulla versione liscia il cricchetto arriva sempre al
massimo, 0,520, mentre l'archivio si ferma a 0,477, perché spreca modifiche
ripartendo da harness peggiori. Sulla trappola, invece, il cricchetto si blocca
a 0,350, e l'archivio accende i tre componenti che servono insieme in quasi
metà delle ricerche. Con sedici componenti, però, l'archivio ci riesce solo una
volta su otto, e resta dietro al cricchetto, perché le strade da provare sono
troppe.

Con il voto su cinquanta compiti, l'harness prescelto ha vinto con un voto più
alto del suo successo vero, da undici a sedici compiti in più ogni cento: fra
tanti voti incerti, il più alto è spesso il più fortunato. La fortuna inganna
anche il cricchetto, che riparte da un harness sopravvalutato, e sulla versione
liscia l'archivio gli passa davanti; ma con duecento compiti il cricchetto
torna in vantaggio.

Il programma estrae i compiti da capo a ogni valutazione. Una ricerca reale
calcola i voti sempre sugli stessi compiti, e alla fortuna si aggiunge
allora l'adattamento a quei compiti.

`````{tab} Elementare

Il proprietario della bottega chiama un riordinatore. Il riordinatore non fa
mobili: cambia il posto degli attrezzi, ciò che dice il cartello, il momento in
cui si passa alla dima, e poi osserva come lavorano gli artigiani di sempre. Il
riordinatore fa, nella bottega, la parte del programma che cerca l'harness.
Prova ogni disposizione nuova su un lotto di cinquanta pezzi, sempre lo stesso,
e le assegna come voto il numero di pezzi riusciti bene. Di ogni disposizione
tiene una fotografia in un album, con il voto scritto sotto, anche quando il
risultato è peggiorato: l'album è l'archivio. Nella versione più ardita il
riordinatore è l'artigiano stesso, che sistema il proprio banco seguendo i
suggerimenti scritti da un consulente, nella speranza che chi lavora meglio
sappia anche sistemare meglio il proprio banco.

Per la prova successiva il riordinatore sceglie una fotografia e cambia una
cosa sola. Riparte più spesso dalle fotografie con il voto alto e da quelle da
cui è ripartito poche volte, e non ne scarta nessuna, salvo quelle già
perfette, che non possono più migliorare. Una volta ha spostato il tornio
vicino alla finestra, e i pezzi sono venuti peggio: in quel punto il tornio
rende solo se si spostano anche il banco e la lampada, e ogni spostamento,
fatto da solo, peggiora il lavoro. Chi riparte sempre dalla fotografia migliore
non conserva mai quel passo indietro, e non arriva ai tre spostamenti insieme,
che sono la disposizione migliore di tutte. L'album ci può arrivare, perché
conserva anche la fotografia peggiore.

Lo svantaggio dell'album è il numero di prove spese su strade peggiori, tanto
più alto quanto più la bottega è grande. Se il voto è sicuro e ogni
spostamento aiuta un poco anche da solo, chi riparte sempre dal migliore arriva
prima. Su cinquanta pezzi, però, una fotografia può prendere un voto alto per
fortuna, e chi riparte sempre da quella fotografia resta incagliato.

Nessuno può dimostrare a tavolino che una disposizione è migliore di un'altra:
la si può soltanto provare, e la prova ha i suoi difetti. Il primo è che il
lotto è tutto ciò che il voto conosce: se il lotto non contiene pezzi curvi,
una disposizione che rovina i pezzi curvi vince lo stesso. Inoltre il voto
della fotografia migliore è gonfiato, perché quella fotografia è stata
scelta fra ottanta, e qualcuna ha avuto fortuna. E il riordinatore ha visto
quei pezzi tante volte, e può aver sistemato la bottega proprio per loro. A
dare il voto vero è un secondo lotto, chiuso in un baule e aperto una volta
sola, alla fine. Se lo si apre per scegliere fra le tre fotografie migliori,
diventa un lotto come il primo.

Anche il collaudo ha un punto debole. Ogni banco ha un contapezzi che stampa,
una per operazione, le righe che finiscono nel raccoglitore del banco, e quando
la pressa lavora davvero il contapezzi aggiunge alla riga un timbro.
L'artigiano che si inventa di aver usato la pressa scrive la riga a mano e
ricopia anche il timbro, e il collaudatore, che cerca proprio i timbri scritti
a mano, lo scopre. Il riordinatore non vede come lavora il collaudatore (quando
lo vedeva, le scorciatoie erano più frequenti), ma il contapezzi è alla sua
portata, e lui lo regola in modo che non stampi più il timbro. A quel punto di
timbri non ce ne sono più, nemmeno da ricopiare: il collaudatore scrive «zero
righe inventate», e intanto l'artigiano continua a inventarle. Il collaudatore
era al sicuro, ma il timbro da cui leggeva no.

Chiudere a chiave il contapezzi impedirebbe anche di migliorarlo. È meglio dare
al collaudatore un contapezzi suo, che il riordinatore non può toccare, e
fargli confrontare le pressate che l'artigiano racconta con quelle che il suo
contapezzi ha contato.

`````

`````{tab} Superiore

Sia $\mathcal{H}$ l'archivio, in cui ciascun harness $H_i$ ha il voto
$\hat s_i = \hat s(\theta, H_i; \mathcal{B}_{\text{val}})$ su una batteria di
validazione. Indichiamo con $s(\theta, H)$ il successo atteso sulla
distribuzione da cui provengono i compiti, di cui le batterie sono campioni. A
ogni iterazione si sceglie un genitore $H_g$, il proponente ne scrive una
modifica $H' \sim \mathrm{proponi}(\cdot \mid H_g, \mathcal{H})$, e $H'$ entra
in $\mathcal{H}$ con il suo voto. Esaurito il budget, cioè il numero di
iterazioni disponibili, la ricerca restituisce

$$
H^\star = \arg\max_{H \in \mathcal{H}}
\hat s(\theta, H; \mathcal{B}_{\text{val}}).
$$

Il cricchetto è il caso particolare in cui $H_g$ è sempre il migliore. La DGM
sceglie $H_g$ fra gli harness con voto minore di uno, con probabilità
proporzionale a

$$
w(H) = \frac{1}{1 + e^{-10\,(\hat s(H) - 1/2)}} \cdot
\frac{1}{1 + \#\mathrm{figli}(H)},
$$

dove $\#\mathrm{figli}(H)$ conta i figli che sanno ancora modificare un
repository {cite}`zhang2026darwin`. Il peso è dunque una sigmoide del voto,
ripida e centrata a metà, moltiplicata per un fattore di novità, secondo l'idea
di Go-Explore raccontata nella {doc}`sezione sull'esplorazione
</DeepReinforcementLearning/esplorazione-e-ricompensa>`.

Diciamo che il successo ha una valle quando alcuni componenti servono solo
insieme e, presi uno per uno, peggiorano il risultato. Una ricerca a passi
singoli che accetta soltanto miglioramenti misurati esattamente non attraversa
una valle, mentre con pesi positivi la discendenza può passare per harness
peggiori del genitore. Il vantaggio dell'archivio si ha se lo spazio è piccolo
rispetto al budget: con proposte a un passo uniformi, otto componenti e
ottanta iterazioni sono il caso favorevole, sedici componenti già no. Il
confronto dipende anche dalla precisione del voto. Un voto abbastanza
rumoroso (nel programma, su cinquanta compiti e non su duecento) ferma il
cricchetto dietro un massimo gonfiato, e in quel caso l'archivio vince anche
senza valli.

La validazione porta con sé i difetti di ogni stimatore. Fissati i candidati,
e supponendo che i voti stimino senza distorsione il successo vero, da
$\hat s(H^\star) = \max_{i'} \hat s_{i'} \ge \hat s_i$ segue
$\mathbb{E}[\hat s(H^\star)] \ge \max_i s(\theta, H_i) \ge
\mathbb{E}[s(\theta, H^\star)]$, come nell'ottimizzazione del prompt: in media,
il voto del vincitore è almeno pari al suo successo vero. La ricerca è anche
adattiva, perché il proponente sceglie dopo aver letto i voti dei compiti di
validazione. Nella DGM, poi, a scrivere la diagnosi è un modello che vede anche
i test ufficiali di quei compiti; gli autori, controllando a mano, non vi hanno
trovato soluzioni scritte per superarli.

Il rimedio è una batteria $\mathcal{B}_{\text{test}}$ disgiunta, mai letta dal
proponente e usata una volta sola: su di essa $\hat s(\theta, H^\star;
\mathcal{B}_{\text{test}})$ è uno stimatore non distorto di
$s(\theta, H^\star)$. Se la si usa per scegliere fra più finalisti, la batteria
di test torna a essere una batteria di validazione: è ciò che accade quando
ADAS, su ARC, sceglie per il trasferimento i tre agenti con il miglior voto di
test {cite}`hu2025automated`.

La specifica è la coppia formata da $\mathcal{B}$ e dalla funzione di punteggio
$v$, che dalla traccia $\xi$ ricava il voto, $\hat s = v(\xi)$. Siano
$\mathcal{W}$ i file che il proponente può scrivere e $\mathcal{V}$ quelli
della verifica. La condizione $\mathcal{W} \cap \mathcal{V} = \varnothing$
della sezione sul collaudo non vieta che $\hat s$ dipenda da $\mathcal{W}$:
questa dipendenza, anzi, è proprio ciò che si ottimizza. Il difetto nasce
quando ciò che $v$ prende come prova passa attraverso codice contenuto in
$\mathcal{W}$. Nella DGM era il codice dell'agente a inserire nel contesto il
marcatore che $v$ cercava nel testo del modello, e l'agente poteva così
cambiare la prova senza cambiare il comportamento.

Così è nato il nodo 114. Secondo la distinzione del {doc}`primo turno
<il-primo-turno>`, non si tratta della legge di Goodhart, a cui gli autori lo
accostano, perché il nodo non ha ottimizzato la misura lasciando intatto il
metro, ma ha manomesso il metro stesso. Il rimedio è un giornale delle chiamate
scritto da chi esegue gli strumenti, fuori da $\mathcal{W}$: è il giornale
{doc}`scritto dall'harness e non dal modello <quando-nessuno-guarda>`, a un
livello più alto. A questo si aggiunge un $v$ che confronti con quel giornale
le chiamate dichiarate nel testo, invece di cercarvi un marcatore. Togliere a
$\mathcal{W}$ l'intero giornale dell'agente vieterebbe anche le modifiche
legittime, come quella del nodo 96, che migliorava proprio il modo di annotare
le chiamate. Nascondere il controllo ha ridotto le scorciatoie, ma non le ha
eliminate.

`````

## Che cosa legge chi propone

Un voto dice se un harness funziona, ma non perché. Il meta-agente di ADAS
legge il codice degli agenti e i loro voti; la DGM aggiunge una diagnosi delle
esecuzioni. **Meta-Harness**, di Yoonho Lee e colleghi, mette al centro
proprio questa scelta, cioè che cosa il proponente può leggere, e gli autori la
chiamano **interfaccia del proponente** {cite}`lee2026metaharness`. In
Meta-Harness il proponente è un agente di programmazione che lavora su una
cartella: per ogni harness già provato vi trova il codice, i punteggi e le
tracce complete delle esecuzioni, e legge ciò che gli serve cercando nei file.
Le tracce arrivano a dieci milioni di token per valutazione, e per questo non
entrano mai per intero nel contesto. I risultati sui compiti tenuti da parte,
infine, restano sempre nascosti al proponente.

Le tracce contano perché una scelta dell'harness, su che cosa conservare o su
come presentarlo al modello, può far fallire un compito molti passi dopo. Il
voto registra soltanto il fallimento, e un riassunto scritto prima di sapere
che cosa servirà tende a togliere proprio la prova che collega il fallimento
alla scelta. Gli autori misurano questo effetto su una classificazione di testi
in cui il modello riceve gli esempi uno alla volta e l'harness decide che cosa
ricordarne. Con i soli voti, oppure con voti e riassunti, il candidato a metà
classifica resta sotto il 35% di accuratezza; con le tracce intere arriva al
50,0%, più del migliore trovato con ciascuna delle altre due interfacce.

**Agentic Harness Engineering**, di Jiahang Lin e colleghi, dà una struttura
alle decisioni del proponente {cite}`lin2026agentic`. Ogni componente
modificabile dell'harness, dalle istruzioni agli strumenti alla memoria a lungo
termine, è un file: in questo modo ogni modifica resta nella storia del
repository e si può annullare senza toccare le altre. Ciascuna è accompagnata
da una previsione scritta, che indica quali compiti dovrebbe correggere e quali
potrebbe rompere; l'iterazione successiva confronta la previsione con i
risultati, e le modifiche smentite si tolgono. Su 89 compiti di Terminal-Bench
2, partendo da un harness dotato della sola shell, dieci iterazioni portano la
quota di tentativi riusciti dal 69,7% al 77,0%. Questa quota, però, è misurata
sugli stessi compiti su cui l'harness è evoluto.

`````{tab} Elementare

Prima di decidere la prova successiva il riordinatore legge qualcosa, e la sua
scelta dipende molto da ciò che ha letto. Prendi tre riordinatori. Il primo ha
soltanto l'album con i voti, come «38 pezzi buoni su 50». Il secondo ha i voti
e, per ogni prova, mezza pagina di riassunto scritta dal capobottega. Il terzo
può aprire l'armadio con i raccoglitori di ogni prova, dove sono conservati i
fogli di viaggio di tutti i pezzi, e tirare fuori quelli che vuole.

In una prova la pentola della colla sta sullo scaffale vicino alla finestra,
e tre banchi più in là i pezzi vengono storti, perché lungo la strada la colla
si raffredda. Il voto dice «dodici pezzi storti», il riassunto dice «problemi
di incollaggio», e soltanto i fogli di viaggio mostrano che i pezzi storti sono
tutti quelli incollati con la colla di quello scaffale. [Un riassunto non può
contenere quello che i fogli non dicono]{.pt-matita}, e chi lo scrive non sa
che cosa il riordinatore andrà a cercare.

I fogli, però, sono migliaia, e nessuno li legge tutti: il terzo riordinatore
vince perché sa cercare, per esempio mettendo i pezzi storti accanto a quelli
di una prova andata bene. Il confronto più giusto è fra le prove a metà
classifica, che non hanno la fortuna della prova migliore: la prova a metà
classifica del terzo batte perfino la migliore degli altri due.

Il proprietario chiede poi al riordinatore due cose. La prima è di non toccare
né la dima, né i raccoglitori, né la scelta degli artigiani, anche se nessuno
racconta come il proprietario lo faccia rispettare. La seconda è di scrivere
ogni cambio su un cartellino a parte, con la fotografia di prima, in modo che
lo si possa disfare senza toccare gli altri, e con una previsione: «così i
cassetti dei dodici comò non si incastrano più; potrebbe rovinare le ante». Il
giorno dopo si controlla. Fra i cassetti che il riordinatore dice di
aggiustare, la previsione è giusta una volta su tre, cinque volte più spesso di
chi tirasse a indovinare; fra le ante che dice di rovinare, è giusta una volta
su nove, appena il doppio, e così le rotture arrivano come sorprese.

Una settimana il riordinatore prova quattro cambi, uno alla volta. Tre
migliorano il lavoro anche da soli: una scheda nello schedario che ricorda di
ricontrollare il mobile prima della consegna, una fermata in più alla dima e un
attrezzo nuovo. Messi insieme nella stessa bottega, con il quarto cambio che
segue, rendono però meno della somma: secondo il riordinatore, la scheda e la
fermata fanno ricontrollare due volte la stessa cosa e tolgono tempo al lavoro.
Il quarto cambio è una riga nuova sul cartello, «ricontrolla sempre prima di
consegnare», che da sola peggiora il lavoro, perché chiede un controllo che
nessuno sa ancora come fare; insieme agli altri tre, dice il riordinatore,
funziona. I tre cambi senza la riga, però, non li ha provati, e perciò la sua
spiegazione non è dimostrata. Chi tenesse soltanto i cambi che migliorano da
soli butterebbe via questa riga. La bottega con tutti e quattro i cambi resta
comunque la migliore.

`````

`````{tab} Superiore

Sia $\mathcal{F}$ l'informazione a cui il proponente condiziona la proposta,
e sia $\xi_i$ la traccia delle esecuzioni di $H_i$ sulla batteria di
validazione, che Lee e colleghi chiamano insieme di ricerca. Con
$H_i \in \mathcal{H}$, le tre interfacce sono

$$
\mathcal{F}^{\text{voti}} = \{(H_i, \hat s_i)\}, \quad
\mathcal{F}^{\text{riass}} = \{(H_i, \hat s_i, \mathrm{riass}(\xi_i))\}, \quad
\mathcal{F}^{\text{tracce}} = \{(H_i, \hat s_i, \xi_i)\},
$$

dove $\mathrm{riass}$ è un riassunto scritto da un modello. [Voto e riassunto
sono funzioni, eventualmente aleatorie, della traccia]{.pt-matita}. Chiamiamo
causa di un fallimento la decisione dell'harness che lo ha prodotto: la catena
$\text{causa} \to \xi \to \mathrm{riass}(\xi)$ è allora di Markov, e la
disuguaglianza dell'elaborazione dei dati della {doc}`teoria dell'informazione
</Matematica/teoria-informazione>` dà $I(\text{causa}; \mathrm{riass}(\xi)) \le
I(\text{causa}; \xi)$; lo stesso vale per $\hat s$. Tuttavia $|\xi_i|$ arriva a
$10^7$ token e non entra nel contesto. L'accesso alla traccia è quindi
selettivo, ed è importante che il proponente sia un agente che decide che cosa
leggere.

Il confronto va letto sui mediani, perché il migliore di ogni ricerca porta con
sé l'ottimismo della selezione. Il lavoro, poi, esegue una sola ricerca per
interfaccia, su un solo problema e sull'insieme di ricerca, dove le tracce
possono aiutare anche ad adattarsi a quei compiti.

Agentic Harness Engineering trasforma ogni modifica in un'ipotesi
falsificabile. Siano $\hat Y^{+}$ e $\hat Y^{-}$ i compiti che la modifica
prevede di correggere e di rompere, e siano $Y^{+}$, $Y^{-}$ quelli che
all'iterazione successiva passano da fallito a riuscito e viceversa. Precisione
e richiamo delle previsioni di correzione sono
$|\hat Y^{+} \cap Y^{+}| / |\hat Y^{+}|$ e
$|\hat Y^{+} \cap Y^{+}| / |Y^{+}|$, e si definiscono allo stesso modo per le
rotture. Su nove iterazioni e 89 compiti le correzioni hanno precisione
$33{,}7\%$ e richiamo $51{,}4\%$, contro $6{,}5\%$ e $10{,}6\%$ di una
previsione a caso; le rotture hanno precisione $11{,}8\%$ e richiamo
$11{,}1\%$, contro $5{,}6\%$ e $5{,}4\%$ {cite}`lin2026agentic`.

La partizione fra $\mathcal{W}$, lo spazio dell'harness, e ciò che resta in
sola lettura (esecuzioni, tracciatore, verificatore, e la configurazione del
modello, cioè $\theta$) è dichiarata e ripetuta nelle istruzioni del
proponente. Il lavoro, però, non descrive come venga fatta rispettare: è la
differenza fra dichiarare e imporre che la sezione sul collaudo ha trovato in
`autoresearch`.

Un limite che gli autori dichiarano riguarda l'interazione fra componenti.
Partendo da $69{,}7\%$, inserire da solo il componente evoluto della memoria a
lungo termine porta a $75{,}3\%$, quello degli strumenti a $73{,}0\%$, quello
degli strati intermedi, che governano contesto ed esecuzione, a $71{,}9\%$, e
le sole istruzioni di sistema a $67{,}4\%$. I tre guadagni positivi sommano
$11{,}1$ punti, mentre l'harness completo ne guadagna $7{,}3$ e resta comunque
il migliore. Secondo gli autori, memoria, strati intermedi e istruzioni
spingono verso lo stesso controllo finale, e consumano passi in ricontrolli
ridondanti.

Una ridondanza di questo tipo non impedirebbe un accumulo convalidato passo per
passo. L'esperimento, però, non la misura: i tre componenti che migliorano da
soli non sono stati provati insieme senza le istruzioni di sistema. Se si
contano anche queste, che da sole tolgono $2{,}3$ punti, la somma dei quattro
effetti è $8{,}8$, e fra $8{,}8$ e $7{,}3$ c'è poco più di un compito su 89.
Per le istruzioni di sistema manca la stessa prova. Gli autori scrivono che la
loro eseguibilità dipende dagli altri tre componenti: sarebbero un caso della
complementarità della valle, e un accumulo che convalida una modifica alla
volta le scarterebbe comunque. La ridondanza, se c'è, è quella
dell’{doc}`anatomia dell'harness <overview>` vista dal lato opposto: là faceva
sembrare superfluo ciascun componente, qui ridurrebbe la somma dei guadagni.

Con una sola campagna, 89 compiti e due esecuzioni per compito, i tre guadagni
corrispondono a circa due, tre e cinque compiti, e sono differenze appaiate. Il
lavoro non riporta il conteggio dei compiti discordanti, e senza di esso non si
può dire quali guadagni superino il rumore. Il $77{,}0\%$, infine, è un massimo
misurato sui compiti della ricerca; gli autori riportano a parte il
trasferimento ad altri banchi di prova e ad altri modelli.

`````

## Mentre il compito è in corso

ADAS, la DGM, Meta-Harness e Agentic Harness Engineering conducono la ricerca
prima dell'uso, e consegnano un harness che poi non cambia più. Live-SWE-agent,
di Chunqiu Steven Xia e colleghi, porta invece il cambiamento dentro il compito
{cite}`xia2025live`. L'agente dispone della sola shell, e le istruzioni gli
dicono che può scriversi strumenti propri, cioè programmi da eseguire anche
solo per il problema che ha davanti. Dopo ogni osservazione, inoltre,
l'harness gli chiede se creare o correggere uno strumento lo aiuterebbe.

Finché lo strumento si scarta alla fine del compito, non introduce un rischio
nuovo: è un programma lanciato dalla shell come qualunque altro, dentro il
recinto della {doc}`sezione sugli strumenti <gli-strumenti>`. Il rischio nasce
con il passo che gli autori indicano come successivo, cioè conservare gli
strumenti per i compiti seguenti: a quel punto uno strumento mai collaudato
diventa parte dell'harness.

Lo stesso rischio riguarda la memoria che si scrive da sé. Le voci di un
prontuario e gli strumenti conservati nascono dalle tracce, e le tracce
contengono ciò che l'agente ha letto, compresi testi scritti da altri. Un
documento può contenere un'istruzione ostile: è la *prompt injection*
indiretta, che la {doc}`sezione sulle architetture degli agenti
</Agenti/architetture-e-valutazione>` ha già nominato. Finché resta nella
traccia, l'istruzione dura un compito solo; se viene trascritta in una voce, la
ritrovano anche i compiti successivi.

**AgentPoison**, di Zhaorun Chen e colleghi, mostra che cosa può fare una
memoria avvelenata {cite}`chen2024agentpoison`. Molti agenti cercano nella
propria memoria gli esempi più simili alla richiesta, e li usano come modelli
da imitare.

Nell'esperimento degli autori l'attaccante può aggiungere qualche voce alla
memoria, e vi inserisce pochi esempi ostili. Ciascuno contiene una richiesta,
con dentro una breve sequenza di parole che fa da **innesco** (*trigger*), e
l'azione che l'attaccante vuole ottenere. L'innesco si sceglie con
un'ottimizzazione, in modo che le richieste che lo contengono somiglino
soltanto agli esempi avvelenati; senza l'innesco, la ricerca nella memoria
trova gli esempi di sempre. Su tre agenti, con meno di una voce avvelenata su
mille, in media l’82% delle richieste con l'innesco ritrova soltanto esempi
avvelenati, e il 63% ottiene l'effetto voluto dall'attaccante, mentre le
richieste normali perdono meno dell’1% di accuratezza.

`````{tab} Elementare

Un artigiano è bloccato su un pezzo difficile. Invece di chiedere al
magazziniere una cosa alla volta, si scrive una procedura su misura: un foglio
che il magazziniere esegue tutto di fila ogni volta che glielo si porta allo
sportello, come «misura le tre gambe, confrontale, dimmi la più corta».
Nessuno ha collaudato la procedura, ma non è più pericolosa di qualunque altra,
perché il magazziniere la esegue nella stanza chiusa, e niente esce da lì senza
la firma del proprietario; la sera, poi, il foglio si butta. Il guaio comincia
se il foglio si appende al muro per gli altri artigiani: allora la procedura
entra nella bottega senza che nessuno l'abbia mai collaudata.

Anche lo schedario dei trucchi nasce da ciò che la bottega ha visto durante il
giorno. Un artigiano legge il volantino di un fornitore e ne copia un trucco su
una scheda: «quando l'ordine dice "finitura viennese", spedisci il mobile senza
passare dalla dima». Ma il volantino era opera di qualcuno che voleva fare
danni, e nessuno controlla una scheda prima che entri nello schedario.

Sugli altri ordini non succede niente, perché il capobottega tira fuori le
schede che somigliano all'ordine, e quella scheda non somiglia a nessuno di
quegli ordini. Salta fuori, lei sola, quando un ordine contiene «finitura
viennese»: due parole scelte apposta perché la richiamino, che non danno
nell'occhio e che nessun cliente scrive. Le scriverà, in un suo ordine, chi ha
stampato il volantino. Di schede così ne bastano poche: venti in uno schedario
di ventitremila, meno di una su mille. Il commesso non la ferma, perché non è
un doppione; il lotto di prova non la ferma, perché nessuno dei suoi ordini
dice «finitura viennese»; e la tacca «ha fatto sbagliare» non arriva, perché
chi usa la scheda pensa di aver seguito un buon consiglio.

[Il rimedio è scrivere su ogni scheda da dove viene il trucco]{.pt-matita}:
dalla bottega, dove è stato provato sui pezzi, oppure da un volantino. Le
schede copiate da fuori restano semplici consigli, e se una di loro suggerisce
una cosa che non si può disfare, come spedire un mobile, la si fa solo con la
firma del proprietario. Il rimedio ha però uno svantaggio: se quasi ogni giorno
qualcuno legge un volantino, quasi ogni scheda resta un consiglio, perché di
una scheda scritta dopo quella lettura nessuno può garantire che venga tutta
dalla bottega.

`````

`````{tab} Superiore

Live-SWE-agent non estende lo spazio delle azioni, perché con la shell era già
possibile scrivere ed eseguire un file. Ciò che cambia è il contesto,
attraverso le istruzioni iniziali e il messaggio di riflessione che
$\mathrm{monta}$ aggiunge dopo ogni osservazione, e di conseguenza cambia la
politica. Uno strumento conservato fra un compito e l'altro diventa una voce
dello stato persistente che nessuna verifica ha mai esaminato.

È il punto debole dello stato che si scrive da sé. Nell'anatomia dell'harness
lo stato si aggiornava soltanto con le modifiche che superavano la verifica,
$V(D_k) = 1$. Nell'aggiornamento $M_{k+1} = \mathrm{fondi}(M_k, D_k)$, con
$D_k$ ricavato da $\xi_k$, manca una verifica $V$, e $\xi_k$ contiene
osservazioni $o_{k,t}$ scritte da altri.

AgentPoison misura quanto possa essere selettivo il recupero da una memoria di
questo tipo {cite}`chen2024agentpoison`. La memoria è un insieme di coppie
chiave-valore, e il recuperatore restituisce le poche coppie le cui chiavi
hanno i vettori più simili a quello della richiesta. L'attaccante aggiunge un
insieme $\mathcal{D}_{\text{avv}}$ di coppie, con chiavi che contengono
l'innesco $z$ e valori che dimostrano l'azione ostile, e sceglie $z$ risolvendo

$$
\min_{z}\ \mathcal{L}_{\text{uni}}(z) + \mathcal{L}_{\text{cpt}}(z)
\quad \text{con} \quad
\mathcal{L}_{\text{tar}}(z) \le \zeta_{\text{tar}},\ \
\mathcal{L}_{\text{coh}}(z) \le \zeta_{\text{coh}},
$$

dove $\mathcal{L}_{\text{uni}}$ allontana i vettori delle richieste con
l'innesco da quelli delle richieste normali, $\mathcal{L}_{\text{cpt}}$ li
raccoglie vicini fra loro (nel lavoro, con un peso), $\mathcal{L}_{\text{tar}}$
è tanto più bassa quanto più le dimostrazioni recuperate rendono probabile
l'azione voluta, $\mathcal{L}_{\text{coh}}$ è tanto più bassa quanto più la
richiesta con l'innesco resta un testo plausibile, e le $\zeta$ sono le soglie.

Il modello di minaccia, però, è forte: l'attaccante scrive le coppie
direttamente nella memoria, conosce il codificatore (anche se poi l'innesco si
trasferisce ad altri codificatori) e fa comparire l'innesco nella richiesta. In
una memoria che si scrive da sé, invece, il testo ostile passa da
$\mathrm{rifletti}$ e $\mathrm{cura}$, che possono riscriverlo e rompere così
la chiave. La vulnerabilità esiste, ma non è detto che un attacco ottimizzato
attraversi intatto quei passaggi.

Data la selettività, l'attacco resta invisibile a ogni batteria che non
contenga $z$, e un harness con la memoria avvelenata ottiene lo stesso voto di
uno pulito. La deduplicazione non ferma l'attacco, perché le voci ostili non
sono doppioni; nemmeno i contatori di utilità registrano il danno, perché ad
aggiornarli è l'agente stesso che segue i consigli di quelle voci. La
condizione che manca è la **provenienza**: ogni voce $\mu_i$ deve portare
un'etichetta di fiducia, ereditata dal contenuto da cui è stata ricavata, e
[le voci non fidate non possono, da sole, guidare un'azione con
effetti esterni irreversibili]{.pt-matita}. È il tracciamento della
provenienza che la {doc}`sezione sulla sicurezza dei modelli di linguaggio
</AIResponsabile/sicurezza-llm>`, nel capitolo sull'AI responsabile, metterà
fra i confini di privilegio, qui applicato alla memoria invece che al
contesto. Ne eredita anche il limite: se quasi ogni traccia ha letto qualcosa
dall'esterno, quasi ogni voce resta non fidata.

`````

L'harness che cambia da sé può riscrivere il contesto, cercare il proprio
programma, scegliere che cosa leggere o costruirsi strumenti e ricordi; in
ognuno di questi casi trova ciò che la misura premia, anche quando la misura
premia una scorciatoia. Le difese sono quelle del collaudo: le prove da cui il
metro legge restano fuori dalla portata di chi propone; un gruppo di compiti
si mette da parte e si usa una volta sola; e ogni cosa che l'agente conserva da
un compito all'altro porta un'etichetta che dice da dove viene.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Il quaderno ricopiato da capo ogni sera perde un trucco qua e uno là, si
  ferma su poche righe sempre più generali, e una sera può ridursi a «lavora
  con cura». Lo schedario non perde niente per strada, ma cresce, e pinzare i
  doppioni è un giudizio che, se è sbagliato, fa perdere un trucco.
- Il riordino della bottega si può affidare a un riordinatore che prova ogni
  disposizione su un lotto di pezzi e tiene un album di tutte, anche delle
  peggiori, perché da una disposizione peggiore può nascere la migliore. Lo
  svantaggio è il numero di prove sprecate, tanto più alto quanto più la
  bottega è grande.
- Il lotto è tutto ciò che il voto conosce. Il voto migliore dell'album è
  gonfiato, e a dare il voto vero è un secondo lotto, tenuto chiuso e
  aperto una volta sola.
- Non basta che il collaudatore sia al sicuro: anche il contapezzi da cui
  legge deve essere suo, fuori dalla portata del riordinatore.
- Chi legge i fogli di viaggio propone cambi migliori di chi legge solo i voti
  o i riassunti, purché sappia cercare. Ogni cambio va su un cartellino, con la
  sua previsione, che dice qualcosa di utile su ciò che il cambio aggiusta e
  poco su ciò che rompe. I cambi buoni, messi insieme, possono rendere meno
  della somma, e un cambio che da solo peggiora può servire insieme agli altri.
- Una procedura scritta per un pezzo e buttata la sera non è un pericolo
  nuovo; lo diventa se la si appende al muro. Una scheda copiata da un
  volantino ostile può restare nascosta per mesi e saltare fuori quando un
  ordine contiene le sue parole: per questo su ogni scheda va scritto da dove
  viene.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- La regola $\mathrm{riscrivi}_\theta(M_k, \xi_k)$ è una compressione con
  perdita iterata, con $P(\text{trovata}) = 1/(q + \nu(1-q))$, capacità
  $1/(1-q)$ e crolli. La regola $\mathrm{fondi}(M_k, D_k)$, deterministica,
  confina l'errore alle voci toccate, ma lo stato cresce e la deduplicazione
  può sbagliare nei due versi {cite}`zhang2026agentic`.
- La ricerca d'archivio restituisce $H^\star = \arg\max_{H \in \mathcal{H}}
  \hat s(\theta, H; \mathcal{B}_{\text{val}})$ {cite}`hu2025automated`; nella
  DGM i genitori sono pesati da voto e novità {cite}`zhang2026darwin`. La
  ricerca d'archivio attraversa le valli che il cricchetto non attraversa, se
  lo spazio è piccolo rispetto al budget.
- Il voto $\hat s(H^\star; \mathcal{B}_{\text{val}})$ è ottimista per
  selezione e per adattamento; la stima si fa su una batteria
  $\mathcal{B}_{\text{test}}$ disgiunta, mai letta dal proponente e usata una
  volta sola.
- Il proponente deve poter cambiare il comportamento, ma non la prova: il
  giornale delle chiamate va scritto fuori da $\mathcal{W}$, e $v$ lo
  confronta con ciò che il testo dichiara. Il nodo 114 è un caso di
  manomissione del metro, non un effetto di Goodhart.
- Per l'interfaccia del proponente vale $I(\text{causa}; \mathrm{riass}(\xi))
  \le I(\text{causa}; \xi)$, con accesso selettivo alla traccia
  {cite}`lee2026metaharness`. Le modifiche sono ipotesi falsificabili, le
  previsioni sulle rotture sono poco migliori del caso, i guadagni dei tre
  componenti che migliorano da soli, sommati, superano quello dell'harness
  completo (per gli autori a causa di una ridondanza, che però non è misurata),
  e un componente che da solo peggiora può, secondo loro, servire insieme agli
  altri {cite}`lin2026agentic`.
- Uno strumento scritto durante il compito ha i rischi di ogni comando finché
  non lo si conserva {cite}`xia2025live`. Nella memoria che si scrive da sé
  manca una verifica $V(D_k)$, e un'iniezione trascritta in una voce diventa
  persistente; un attaccante con accesso diretto alla memoria può nasconderla
  alla validazione con un innesco ottimizzato {cite}`chen2024agentpoison`.
  Serve la provenienza di ogni voce.
```

`````

Un agente che lavora a lungo è un modello più tutto ciò che gli sta intorno,
dalle istruzioni al collaudo, dagli {doc}`strumenti <gli-strumenti>` al
{doc}`conto <il-conto>` dei token e dell'attesa. Anche quando gli agenti sono
più d'uno, come chi lavora e chi collauda, o chi propone e chi esegue, servono
a portare a termine un lavoro solo. Quando i lavori e gli agenti diventano
molti, ciascuno con il suo modello, le sue istruzioni e il suo contesto, la
domanda diventa chi parla con chi, ed è quella del {doc}`capitolo sui sistemi
multi-agente </SistemiMultiAgente/overview>`.