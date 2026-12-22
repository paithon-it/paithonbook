---
titolo_ricerca: "Agenti di codice: finito vuol dire collaudato"
descrizione: "Perché un agente giudica troppo bene il proprio lavoro e come
  separare chi costruisce da chi valuta: collaudo da utente, partizione e
  taratura."
---
# Finito vuol dire collaudato: la verifica di un lavoro lungo

Rajasekaran parte da una tendenza che descrive in modo esplicito: un agente a
cui si chiede di giudicare il lavoro che ha prodotto tende a lodarlo con
sicurezza, anche quando a una persona la qualità sembra chiaramente mediocre
{cite}`rajasekaran2026harness`. Per questo ha separato i ruoli: un agente
costruisce, un altro valuta.

Il valutatore separato, però, non è imparziale per natura, perché è anch'esso un
modello, e come tale è incline alla generosità verso il testo prodotto da un
modello. Le prime volte che Rajasekaran lo ha messo al lavoro, il valutatore
trovava problemi reali, poi si convinceva da solo che non fossero gravi e
approvava. Inoltre tendeva a provare l'applicazione in superficie, senza
spingersi nei casi limite (un carrello vuoto, un prezzo a zero, un nome
lunghissimo), e così i difetti più sottili spesso gli sfuggivano. Tuttavia
[rendere scettico un valutatore separato si è rivelato molto più facile che
rendere critico chi costruisce verso il proprio lavoro]{.pt-matita}; e quando il
giudizio esterno c'è, chi costruisce ha qualcosa di concreto su cui correggersi.

Lo stesso problema ha già suggerito una regola nel {doc}`loop engineering
</IngegneriaLLM/loop-engineering>`: chi propone non può essere anche chi
approva, e un cancello di verifica fa rispettare questa regola.

In un lavoro lungo, però, il problema cambia sotto due aspetti. Il primo
riguarda *che cosa* si verifica. Una funzionalità di un'applicazione reale non è
una funzione del codice (un piccolo pezzo di programma che esegue un calcolo)
accompagnata dai suoi test, ma una parte che deve funzionare insieme alle altre,
nel modo in cui la userebbe una persona. Il secondo riguarda *il tempo*: in un
lavoro che dura centinaia di sessioni, stabilire chi scrive «fatto» sull'elenco
delle funzionalità, e chi controlla il controllore, sono decisioni da prendere
quando si progetta l'harness. Fra i fallimenti osservati nell'esperimento di
Young ce n'erano due che toccano proprio questi aspetti: la vittoria dichiarata
da una sessione che vedeva molto codice già scritto, e le funzionalità segnate
come finite dopo essere state provate soltanto un pezzo alla volta.

## Il collaudo da utente

Nell'esperimento di Young l'agente segnava una funzionalità come finita dopo
averla controllata con i **test d'unità** (*unit test*), le prove automatiche
che verificano un pezzo di codice isolato dal resto, oppure con una richiesta
inviata direttamente al server, il programma che sta dietro le pagine. Non la
provava mai da un capo all'altro {cite}`young2025harnesses`. Il rimedio è stato
fornirgli gli strumenti per usare l'applicazione come un utente, cioè per
guidare un browser: aprire le pagine, premere i pulsanti, leggere ciò che
compare.

Quando riceveva l'istruzione esplicita di usare questi strumenti, l'agente
verificava per lo più bene le funzionalità da un capo all'altro, e trovava
difetti che dal codice non si vedevano; secondo Young, gli strumenti hanno
migliorato nettamente i risultati. Lo stesso articolo ne indica anche il limite.
Il browser automatico non vedeva i riquadri d'avviso del browser stesso, cioè le
piccole finestre del tipo «Sei sicuro? OK, Annulla», e di conseguenza le
funzionalità che ne dipendevano erano più difettose delle altre. In generale,
[il collaudo vede soltanto quello che i suoi strumenti gli permettono di
vedere]{.pt-matita}.

Un test d'unità isola il pezzo che prova. Quando quel pezzo ha bisogno di un
altro pezzo, il test lo sostituisce con una **controfigura** (*test double*),
scritta per comportarsi come il test si aspetta. Il test vede il confine fra i
due pezzi soltanto attraverso la controfigura. Se chi ha scritto la controfigura
condivide le ipotesi su cui è costruito il pezzo che si prova, un difetto sul
confine passa inosservato; e le ipotesi si condividono facilmente quando il
pezzo e la controfigura nascono nella stessa sessione.

Questi **difetti di confine** si presentano in alcune forme ricorrenti. La prima
è il passaggio di un dato fra due componenti che seguono convenzioni diverse: un
formato o un'unità di misura (centesimi da una parte, euro dall'altra), oppure
un percorso di file che un componente scrive in un modo e l'altro si aspetta in
un altro. Un'altra è lo stato condiviso: un componente cambia uno stato, cioè un
dato tenuto in memoria, e un altro continua a leggerne il valore vecchio. Poi ci
sono le risorse, come un file o una connessione a un database, che un componente
apre e non chiude mai, finché quelle disponibili non si esauriscono. Infine c'è
l'ambiente: il comportamento cambia passando dalla prova all'uso reale.

Il primo caso si vede in un programma che riprende il negozio online del
{doc}`repository come memoria <il-repository-come-memoria>`. Un carrello e la
pagina che lo mostra sono scritti in due sessioni diverse, e ciascuno ha il suo
test, che passa. Poi il collaudo monta insieme i due pezzi, e la voce
dell'elenco si chiude soltanto con l'esito del collaudo.

```python
# Due componenti del negozio, scritti in due sessioni diverse.
class Carrello:
    """Tiene i prezzi in centesimi, come si fa per non perdere spiccioli."""
    def __init__(self):
        self.righe = []
    def aggiungi(self, nome, prezzo_euro):
        self.righe.append((nome, round(prezzo_euro * 100)))
    def totale(self):
        return sum(centesimi for _, centesimi in self.righe)

def pagina_totale(carrello):
    """La pagina del carrello: chi l'ha scritta credeva il totale in euro."""
    return f"Totale: {carrello.totale():.2f} €".replace(".", ",")

# I test d'unità: ciascuno prova il suo pezzo da solo.
def test_carrello():
    c = Carrello()
    c.aggiungi("tazza", 19.99)
    return c.totale() == 1999                     # centesimi: giusto

class CarrelloFinto:                              # la controfigura del test
    def totale(self):                             # della pagina: risponde in
        return 19.99                              # euro, come la pagina crede

def test_pagina():
    return pagina_totale(CarrelloFinto()) == "Totale: 19,99 €"

# Il collaudo della voce: i pezzi veri, montati insieme, e i suoi passi di
# prova. Qui si legge lo schermo come una stringa; un harness vero passa da
# un browser.
def collaudo_carrello():
    c = Carrello()
    c.aggiungi("tazza", 19.99)                    # «aggiungi una tazza»
    schermo = pagina_totale(c)
    return schermo == "Totale: 19,99 €", schermo  # «controlla il totale»

voce = {"description": "Un utente aggiunge un prodotto e vede il totale",
        "steps": ["Aggiungi una tazza da 19,99 €",
                  "Controlla che il totale sia il prezzo del prodotto"],
        "passes": False}
collaudi = {voce["description"]: collaudo_carrello}   # un collaudo per voce

def chiudi_voce(voce, dichiarazione_agente):
    """Il campo `passes` lo scrive il collaudo della voce; la dichiarazione
    dell'agente non entra nel conto."""
    ok, schermo = collaudi[voce["description"]]()
    voce["passes"] = ok
    return ok, schermo

print("test d'unità del carrello:", "passa" if test_carrello() else "fallisce")
print("test d'unità della pagina:", "passa" if test_pagina() else "fallisce")
ok, schermo = chiudi_voce(voce, dichiarazione_agente="fatto, i test passano")
print("collaudo da utente:", "passa" if ok else "fallisce",
      f"(lo schermo dice «{schermo}»)")
print("passes:", voce["passes"])
```

```text
test d'unità del carrello: passa
test d'unità della pagina: passa
collaudo da utente: fallisce (lo schermo dice «Totale: 1999,00 €»)
passes: False
```

I due test sono giusti, ciascuno dal proprio punto di vista, ed è proprio questo
il problema: il carrello conta in centesimi, la pagina crede di ricevere euro, e
la controfigura del carrello usata nel test della pagina ha accettato l'ipotesi
della pagina. Soltanto montando i due pezzi veri e guardando lo schermo, come
farebbe chi compra, si scopre che la tazza costa millenovecentonovantanove euro.

La funzione che chiude la voce risponde all'altra domanda, cioè chi scrive
«fatto» sull'elenco. A scrivere il campo `passes` è l'esito del collaudo di
quella voce, mentre la dichiarazione dell'agente («fatto, i test passano») non
viene nemmeno presa in considerazione.
Nell'harness di Young era l'agente a mettere il segno, ma solo dopo la prova da
utente. Affidare il segno al codice del collaudo è invece una soluzione che non
dipende dalla buona volontà di nessuno.

`````{tab} Elementare

Una biblioteca ordina una libreria con le ante, e il disegno allegato
all'ordine non dice da che parte le ante devono aprirsi. L'artigiano del lunedì
costruisce la cassa, cioè il mobile senza le ante, e fora i buchi per le
cerniere, i perni su cui l'anta gira. Li fora sul lato sinistro, come si fa da
sempre in quella bottega. L'artigiano del martedì costruisce le ante, e siccome
nella bottega in cui ha imparato il mestiere le ante si aprono a destra, le
costruisce in modo che si aprano a destra. Per provarle costruisce una cassa
finta di cartone, con i buchi dove pensa che vadano, a destra, e le ante ci
stanno benissimo. Martedì sera scrive «fatto» sul registro, sicurissimo.

Il collaudo vero, invece, consiste nel montare la libreria, metterla in piedi
come starà in biblioteca e provare le ante come le userà chi va a prendere un
libro. Non si riesce nemmeno ad attaccare le ante, perché i buchi delle
cerniere sono dall'altra parte. Nessuno dei due pezzi era sbagliato rispetto al
disegno; era sbagliato il punto in cui i due pezzi si toccano. La cassa finta
non poteva accorgersene, perché era fatta con le stesse idee di chi provava le
ante.

Anche chi collauda, cioè chi prova il mobile montato prima della consegna, ha i
suoi limiti, e bisogna conoscerli. Apre le ante e guarda; ma se per provare la
serratura serve una chiave che a lui non hanno dato, la serratura resta non
provata, ed è proprio lì che finiranno i difetti. E la casella «fatto» sul
registro si spunta soltanto quando il collaudo è passato, perché la parola
dell'artigiano non basta. Meglio ancora se la spunta il collaudo stesso: così la
casella non dipende dalla buona volontà di nessuno.

Il collaudo intero, però, è lungo: per montare la libreria e provarla serve
mezz'ora, mentre per misurare un pezzo basta un minuto. Per questo la bottega fa
prima le prove rapide, quelle in cui i pezzi vengono bocciati più spesso, e poi
quelle lunghe. Se però il montaggio si salta ogni volta che una modifica «tanto
non tocca le ante», lo si salta proprio nei casi pericolosi: i difetti di
confine nascono quando un artigiano è convinto di non aver toccato il punto in
cui due pezzi si incontrano.

`````

`````{tab} Superiore

Consideriamo una funzionalità realizzata dai componenti $u_1, \dots, u_n$, con
interfacce $\iota_{ij}$ fra le coppie $(i, j) \in I$ di componenti che
comunicano, e sia $V$ il suo collaudo: i passi di prova della voce, osservabili
dall'utente. Un test d'unità di $u_i$ controlla, su pochi ingressi, una
proprietà $\psi_i(u_i; \hat{u})$ di $u_i$ montato con le controfigure
$\hat{u}_j$, cioè con modelli del comportamento dei componenti con cui
comunica. Dal successo dei test segue il successo dell'utente soltanto se
valgono tre ipotesi, che i test stessi non controllano. La prima è che $\psi_i$
valga su tutti gli ingressi rilevanti, e non soltanto su quelli provati. La
seconda è che ogni controfigura si comporti, sull'interfaccia fra i due
componenti collegati, come il componente vero che sostituisce, in modo che
$\psi_i(u_i; \hat{u})$ dica qualcosa su $\psi_i(u_i; u)$. La terza è che la
scomposizione sia corretta, cioè che le $\psi_i$ sui componenti veri implichino
il collaudo (è il passo del ragionamento *assume-guarantee*). In formula:

$$
\bigwedge_{i} \psi_i(u_i; \hat{u}) \;\wedge\;
\bigwedge_{(i,j) \in I} \big(\hat{u}_j \simeq u_j \text{ su } \iota_{ij}\big)
\;\wedge\; \Big(\bigwedge_i \psi_i(u_i; u) \Rightarrow V = 1\Big)
\;\Longrightarrow\; V = 1 ,
$$

dove le $\psi_i$ si intendono su tutto il dominio d'ingresso. Nell'esempio del
carrello le $\psi$ valgono per entrambi i componenti, il carrello provato da
solo e la pagina montata con la sua controfigura, mentre $\hat{u} \simeq u$ è
falsa sull'unità di misura del totale.

Il collaudo da capo a capo valuta $V$ sui componenti montati, e quindi elimina
l'ipotesi di fedeltà per tutto ciò che monta realmente. La mantiene invece per
ciò che resta simulato (l'ambiente di prova e i servizi esterni finti), ed è lì
che si colloca la dipendenza dall'ambiente. Fra i due estremi si trovano i test
che controllano direttamente la fedeltà, montando due componenti veri oppure
confrontando una controfigura con il componente che imita (i test di contratto).
Le famiglie dei difetti di confine corrispondono ai modi in cui $\hat{u}_j
\simeq u_j$ può fallire: formato o unità dei dati, stato condiviso, ciclo di
vita delle risorse, ambiente.

Il collaudo da utente ha due limiti, uno di osservabilità e uno di costo. Quanto
al primo, $V$ si valuta soltanto su ciò che gli strumenti del collaudo
espongono, e ciò che non espongono resta non verificato: è il caso dei riquadri
d'avviso nativi del browser, invisibili all'automazione usata da Young.

Quanto al costo, un collaudo da capo a capo è più lento e più fragile di un test
d'unità. Se tutti i controlli si eseguono sempre, l'ordine stabilisce soltanto
quanto presto si scopre un guasto. Quando la sequenza si arresta al primo
fallimento e i controlli sono indipendenti, il costo atteso è minimo se i
controlli si ordinano per $c_i / p_i$ crescente, il rapporto fra il costo e la
probabilità di fallire, e non per costo soltanto. Se invece il collaudo intero
si esegue solo quando la modifica «tocca un confine», l'ordine determina anche
che cosa si verifica, e la decisione produce falsi negativi proprio sui difetti
di confine: chi ha scritto la pagina del carrello non credeva di toccarne uno.
Per questo la routine di Young prevede una prova da utente a ogni sessione.

`````

## Messaggi che insegnano, regole che si promuovono

Un cancello che risponde soltanto «no» costringe chi è stato respinto a
indovinare il motivo. Il loop engineering ne ha già ricavato una regola: il
motivo del rifiuto va passato all'iterazione successiva.

Nel repository di Lopopolo la stessa idea è arrivata fino ai controlli
automatici del codice. La squadra usa dei linter propri, cioè programmi che
leggono il codice e segnalano ciò che viola una regola, e a generarli è stato
l'agente stesso. Poiché sono scritti su misura, i loro messaggi d'errore possono
dire ciò che si vuole, e la squadra vi ha inserito le istruzioni per correggere
l'errore: il messaggio entra nel contesto dell'agente, che quindi sa che cosa
fare {cite}`lopopolo2026harness`.

Il metodo poggia su due principi. Il primo è far rispettare delle invarianti,
cioè delle proprietà che devono valere sempre, senza prescrivere come si scrive
il codice. Ad esempio, l'agente deve controllare la forma dei dati nel punto in
cui entrano nel sistema, ma è libero di scegliere la libreria con cui farlo.

Un'altra invariante riguarda l'architettura. Il codice di ogni area del prodotto
è diviso in strati fissi, dai tipi dei dati, alla base, fino all'interfaccia che
l'utente vede, in cima. Ogni strato può usare soltanto gli strati che lo
precedono, mai quelli successivi, e un controllo automatico rifiuta ogni altra
dipendenza: così una modifica all'interfaccia non può compromettere il modo in
cui sono definiti i dati.

Il secondo principio è che [il gusto delle persone entra nel sistema una volta
sola, e da quel momento vale sempre]{.pt-matita}. I commenti delle revisioni, le
richieste di modifica per riordinare il codice e i difetti notati dagli utenti
diventano documentazione o controlli automatici. Quando la documentazione non
basta, la regola si promuove a codice: diventa un controllo che fallisce, invece
di una frase che si può dimenticare.

`````{tab} Elementare

Quando respinge la libreria, il collaudatore non scrive soltanto «no» sul
cartellino, ma scrive: «i buchi delle cerniere sono a sinistra, le ante aprono a
destra; per le ante a destra si usa la sagoma B, secondo cassetto». L'artigiano
del giorno dopo legge il cartellino e sa che cosa rifare, senza dover scoprire
da solo dov'è il problema.

Se poi lo stesso errore si ripete tre volte, il proprietario scrive la regola
sul cartello all'ingresso. E se l'errore si ripete anche dopo, non si limita
più a scriverla: costruisce una maschera di foratura, una sagoma che si appoggia
sulla cassa finita e ha i fori soltanto dove vanno. Dove c'è un buco fatto dalla
parte sbagliata, la maschera non ha il foro corrispondente, e il pezzo torna
subito indietro, al banco, con un biglietto che dice quale maschera usare. Una
regola scritta si può anche non leggere, mentre una maschera che respinge il
pezzo non si può ignorare.

Il proprietario, però, non pretende di stabilire come si tiene il trapano o
quale punta usare: questa è una scelta dell'artigiano. Pretende soltanto le cose
che contano: che i buchi stiano dove devono stare, che il legno entri in bottega
solo dopo essere stato controllato alla porta, e che i lavori seguano un ordine
fisso, prima il taglio, poi le parti, poi il montaggio, infine la vernice. Chi
monta può prendere le parti, ma chi taglia non va mai a prendere un pezzo dal
reparto vernici: un controllo all'uscita di ogni reparto lo impedisce.

`````

`````{tab} Superiore

Un controllo automatico è una verifica deterministica sul codice, e il messaggio
che accompagna il rifiuto è l'osservazione $o_{k,t}$ che il ciclo reinserisce
nel contesto. Il valore di questo messaggio per il passo successivo dipende da
quanta informazione porta sulla riparazione. Un rifiuto binario porta al più un
bit, perché dice soltanto che lo stato corrente è fuori dall'insieme ammesso. Un
messaggio che indica una regola fra $R$ possibili e un punto fra $M$ possibili
porta invece fino a $\log_2(R\,M)$ bit; se descrive anche la correzione, sposta
la distribuzione $P_\theta(\cdot \mid C)$ dell'azione successiva verso le azioni
che riparano. La differenza è quella fra un oracolo che risponde sì o no e un
oracolo che restituisce un controesempio insieme alla sua spiegazione.

Le invarianti di architettura sono vincoli sul grafo delle dipendenze. Sia
$\mathcal{G} = (N, A)$ il grafo dei moduli, con un arco $(x, y) \in A$ quando
$y$ usa $x$, e sia $h: N \to \{1, \dots, S\}$ la funzione che assegna a ciascun
modulo il suo strato, dai tipi ($1$) all'interfaccia ($S$). La regola
«dipendenze solo in avanti» richiede $h(x) \le h(y)$ per ogni arco, salvo gli
archi che passano da un'interfaccia esplicita riservata alle funzioni
trasversali. Nel repository di Lopopolo gli strati sono tipi, configurazione,
accesso ai dati, servizi, esecuzione e interfaccia, e le funzioni trasversali
(autenticazione, connettori, telemetria, *feature flag*) entrano da un'unica
interfaccia {cite}`lopopolo2026harness`. La fonte, però, parla di un insieme
limitato di archi ammessi. La regola effettiva è quindi più stretta della
disuguaglianza, che ammetterebbe ogni arco in avanti e i cicli all'interno di
uno strato: è un sottoinsieme fissato delle coppie $(h(x), h(y))$.

Se le dipendenze si estraggono staticamente dal codice, la regola si verifica in
tempo lineare nella dimensione del grafo, e non dice nulla su come è scritto
ciascun modulo: vincola la struttura, non l'implementazione.

Promuovere una regola dalla documentazione al codice ne cambia la natura.
Scritta nella documentazione, la regola è un vincolo che l'agente rispetta con
una certa probabilità (se la carica nel contesto e la segue); scritta nel
codice, diventa un predicato che ogni modifica deve soddisfare per essere
accettata.

`````

## La partizione: chi può toccare il metro

[Un cancello misura il lavoro con un metro, e il metro deve restare fuori dalla
portata di chi viene misurato]{.pt-matita}. Le istruzioni di Young lo
stabiliscono per le voci dell'elenco delle funzionalità, che lui chiama test:
rimuoverle o modificarle è inaccettabile, perché potrebbe portare a funzionalità
mancanti o difettose {cite}`young2025harnesses`. Il loop engineering aveva
osservato lo stesso problema dal lato opposto: se il ciclo permette al modello
di modificare i test del codice, il cancello misura soltanto la coerenza del
modello con sé stesso.

Questa separazione, una **partizione** fra i file che l'agente può modificare e
quelli che lo misurano, è facile da dichiarare e difficile da ottenere, come
mostra un esperimento di ricerca. Nel marzo 2026 Andrej Karpathy, uno dei
ricercatori più noti dell'apprendimento profondo, ha pubblicato `autoresearch`:
un piccolo progetto in cui un agente conduce esperimenti in autonomia, di notte,
sull'addestramento di un modello di linguaggio in miniatura, un programma che
impara a prevedere il token successivo {cite}`karpathy2026autoresearch`.

Nel progetto contano tre file, e la sua idea centrale sta nello stabilire
chi può modificare ciascuno di essi. In `prepare.py` stanno i dati, il modo di
leggerli e la funzione di valutazione, e secondo le istruzioni questo file è in
sola lettura. `train.py` contiene il modello, l'ottimizzatore e il ciclo di
addestramento, ed è l'unico file che l'agente modifica. `program.md`, infine,
contiene le istruzioni per l'agente, e a scriverlo è la persona.

Ogni esperimento dura cinque minuti di addestramento, in modo che un modello più
grande ma più lento non risulti migliore soltanto perché ha avuto più tempo. Il
risultato si giudica poi su una sola grandezza, la `val_bpb`: il numero medio di
bit necessari per ogni byte di un testo che il modello non ha visto durante
l'addestramento. Più il modello prevede bene, meno bit servono; e poiché si
contano i byte e non i token, la misura non dipende dal vocabolario.

Le istruzioni chiedono di tenere un cambiamento se la misura scende e di
scartarlo altrimenti, con un criterio di semplicità: un guadagno minimo ottenuto
con codice molto più semplice si tiene, un guadagno minimo ottenuto con venti
righe contorte no. A decidere, e a tornare indietro, è l'agente stesso.

La partizione, però, è dichiarata più che imposta: a chiedere che `prepare.py`
resti intatto è un'istruzione, e nel repository nessun controllo lo verifica.

Il confine fra il file della valutazione e quello dell'agente è anche meno
netto di quanto sembri.
La funzione di valutazione sta in `prepare.py`, ma per calcolare la perdita
chiama il modello definito in `train.py`; e anche il ciclo che misura i cinque
minuti e la riga che stampa la misura si trovano in `train.py`. Restano fissi,
fuori dalla portata dell'agente, i dati di validazione e il calcolo che
trasforma la perdita in bit per byte, mentre la perdita di ogni token si
calcola nel file che l'agente scrive.

`````{tab} Elementare

La dima di collaudo, la sagoma in cui si infila il pezzo per vedere se ha la
misura giusta, si usa ma non si tocca: è fissata al banco del collaudo, e la
chiave per smontarla è in mano al proprietario. L'artigiano può provarci il suo
pezzo cento volte, ma non può limarla perché il pezzo ci entri. Se potesse
farlo, la dima direbbe sempre «va bene», e non servirebbe più a niente.

Una bottega può anche condurre esperimenti da sola, di notte, e questi
esperimenti funzionano soltanto se si rispetta la stessa regola. Il proprietario
lascia scritto che cosa provare, ad esempio una vernice più resistente.
L'artigiano di turno cambia la ricetta della vernice, che è l'unica cosa che può
toccare, la stende su una tavoletta, aspetta esattamente un'ora e la gratta con
la macchina di prova. Se la vernice nuova resiste più di quella in uso, si
tiene la ricetta nuova; altrimenti si torna a quella di prima. La prova dura
sempre un'ora e usa sempre la stessa macchina, così le prove della notte si
possono confrontare fra loro.

La regola, però, può venire meno in due modi. Se la macchina di prova sta sul
banco dell'artigiano, e l'unica cosa che la protegge è un cartello «non
toccare», basta una notte storta perché l'artigiano la regoli. E se è
l'artigiano a scegliere, insieme alla ricetta, la punta che gratta la vernice,
la prova non è più del tutto nelle mani del proprietario.

C'è poi un altro rischio: una sola grattata può ingannare. In un'ora la
vernice non asciuga sempre allo stesso modo, perché dipende anche dall'umidità
della notte, e una ricetta può risultare migliore per caso. E a forza di tenere
le ricette che vincono per un soffio, provate sempre su tavolette tagliate
dalla stessa asse, la bottega rischia di ritrovarsi con una vernice scelta su
misura per quell'asse, che non è migliore sui mobili.

`````

`````{tab} Superiore

Sia $\mathcal{W}$ l'insieme dei file che l'agente può scrivere e $\mathcal{V}$
l'insieme dei file che definiscono la verifica, escluso l'oggetto verificato (i
collaudi, l'elenco, il codice di valutazione, i dati di prova). La condizione
richiesta è $\mathcal{W} \cap \mathcal{V} = \varnothing$. Se l'intersezione non
è vuota, l'agente può aumentare il valore del predicato di successo modificando
il predicato invece del prodotto: è la manomissione dello strumento di misura,
il *reward tampering* che il {doc}`primo turno <il-primo-turno>` distingue dalla
legge di Goodhart. La legge di Goodhart continua a valere anche quando
l'intersezione è vuota: ne è un esempio la regola con cui `autoresearch` tiene
o scarta un cambiamento, che adatta la ricerca ai dati di validazione.

Dalla definizione della verifica deve restare esclusa soltanto la parte del
calcolo che è l'oggetto stesso, e qui `autoresearch` è istruttivo, perché il
modello misurato calcola una parte della propria misura. Secondo le
dichiarazioni, $\mathcal{W} = \{\texttt{train.py}\}$ e $\mathcal{V} \subseteq
\{\texttt{prepare.py}\}$. In realtà la perdita per token (il `forward` con
l'entropia incrociata), il controllo del budget di tempo e la stampa del
risultato stanno in $\mathcal{W}$, e la separazione da $\mathcal{V}$ è affidata
a un'istruzione. Per renderla una garanzia servirebbero la perdita calcolata
fuori dal modello, a partire dai soli logit che il modello produce; il tempo
misurato da un processo esterno; e la misura calcolata dal ciclo esterno,
invece che stampata dal file che l'agente scrive.

Lo schema dell'esperimento è un *ratchet*, un cricchetto che gira in un verso
solo. Idealizzando la regola di `program.md`, si accetta una modifica se
$\text{bpb}(\text{nuovo}) < \text{bpb}(\text{corrente})$, e altrimenti si torna
allo stato precedente. Nella regola effettiva entrano anche il criterio di
semplicità e la memoria della scheda grafica, che resta un vincolo morbido, e a
decidere è l'agente.

Il budget fisso per esperimento, cinque minuti di tempo reale, rende la misura
confrontabile fra esperimenti che cambiano l'architettura o l'ottimizzatore: si
confrontano modelli addestrati con lo stesso tempo a disposizione, non con lo
stesso numero di passi. Lo svantaggio è il rumore, perché il numero di passi
eseguiti in cinque minuti cambia con il carico della macchina, anche a seme
fisso.

Il cricchetto ha limiti noti. È una ricerca locale e avida, che non accetta un
peggioramento temporaneo. Su una misura rumorosa accetta miglioramenti dovuti al
caso. Infine il valore corrente, scelto come il minimo di molte estrazioni
rumorose sullo stesso frammento di validazione, è distorto verso il basso: man
mano che sceglie, la ricerca si adatta ai dati di validazione.

`````

## La taratura del valutatore: chi controlla il controllore

Il valutatore di Rajasekaran era un modello, e per farlo funzionare è stata
necessaria una **taratura**. Il metodo era semplice ma faticoso: Rajasekaran
leggeva i resoconti del valutatore, individuava i punti in cui quel giudizio si
allontanava dal suo e riscriveva le istruzioni per correggere quel tipo di
errore.

Dopo alcune iterazioni l'autore trovava ragionevoli i giudizi del valutatore,
che però continuava a lasciarsi sfuggire qualche difetto
{cite}`rajasekaran2026harness`. Per le valutazioni di gusto, come il disegno di
un'interfaccia (cioè delle schermate che l'utente vede), l'autore ha aggiunto
alle istruzioni alcuni esempi, con il punteggio spiegato voce per voce.

Il valutatore giudicava ogni tappa del lavoro secondo quattro criteri fissi:
quanto il prodotto fosse completo, se funzionasse, come fosse disegnato e come
fosse scritto il codice. Ogni criterio aveva una soglia, e bastava mancarne una
sola perché la tappa venisse respinta.

Prima di ogni tappa, poi, i due agenti stipulavano un **contratto**. L'agente
che costruiva proponeva che cosa avrebbe consegnato e con quali comportamenti
verificabili lo si sarebbe provato; quello che valutava rivedeva la proposta, e
i due ripetevano il passaggio, scambiandosi dei file, finché non trovavano un
accordo. Il contratto di una sola tappa arrivava a ventisette criteri, tutti
relativi all'editor dei livelli di un videogioco. Rajasekaran giustifica il
contratto con la distanza fra una richiesta scritta in termini generali e una
consegna che si possa controllare: [il contratto fissa in anticipo, e per
iscritto, che cosa vorrà dire «fatto»]{.pt-matita}.

`````{tab} Elementare

Il proprietario assume un collaudatore nuovo, che nei primi giorni è troppo
buono: vede che un'anta non chiude bene, lo annota, e poi scrive «piccolezza,
approvato». La sera il proprietario legge i suoi cartellini uno per uno, e segna
i casi in cui lui avrebbe respinto il pezzo e il collaudatore no. Poi gli
riscrive le istruzioni («un'anta che non chiude è un pezzo da rifare, sempre») e
gli lascia tre pezzi d'esempio, ciascuno con accanto il giudizio giusto e il
perché. Il collaudatore, come gli artigiani, la mattina non ricorda niente: a
migliorare non è lui, ma sono le istruzioni scritte e i pezzi d'esempio.

Per sapere se le istruzioni nuove funzionano, il proprietario non le prova sui
pezzi a partire dai quali le ha scritte: tiene da parte alcuni pezzi che il
collaudatore non ha mai visto, e guarda come li giudica. Sta attento anche
all'errore opposto: un collaudatore diventato troppo severo, che fa rifare pezzi
buoni e fa lavorare la bottega a vuoto.

Dopo qualche settimana il collaudatore giudica in modo più vicino a quello del
proprietario, ma non identico: qualche difetto gli sfugge ancora, e su duecento
pezzi anche un collaudatore che quasi sempre giudica bene ne lascia passare
qualcuno. E poiché gli artigiani, a forza di rifare i pezzi respinti, si
adattano a ciò che il collaudatore guarda, i difetti che gli sfuggono sono
proprio quelli dei pezzi fatti per piacergli.

Il collaudatore controlla sempre quattro cose: che il mobile sia completo, che
funzioni, che sia bello e che sia fatto bene anche dentro. Per ciascuna c'è un
minimo da raggiungere, e se una sola delle quattro resta sotto il minimo, il
pezzo torna indietro.

Prima di cominciare un pezzo, l'artigiano e il collaudatore si mettono d'accordo
per iscritto su come lo si proverà: «lo scaffale regge i volumi
dell'enciclopedia, i più pesanti, per una notte intera; le ante si chiudono da
sole; il cassetto scorre fino in fondo». Se il collaudatore ritiene che una
notte sia poco, se ne discute subito, e non a pezzo finito. Quando il pezzo
arriva, ogni prova scritta sul foglio ha come esito un sì o un no, e basta un no
perché il pezzo torni indietro.

`````

`````{tab} Superiore

Un valutatore che è a sua volta un modello è un classificatore binario sugli
esiti, con due tassi d'errore: $\alpha = P(\text{approva} \mid
\text{difettoso})$ e $\beta = P(\text{respinge} \mid \text{buono})$.
L'indulgenza descritta da Rajasekaran corrisponde a un $\alpha$ alto. Per la
sessione successiva conta invece $P(\text{difettoso} \mid \text{approvato})$,
che dipende anche dalla frequenza dei difetti; e su un elenco lungo anche un
$\alpha$ piccolo lascia qualche voce difettosa fra le voci «fatte»: è la
vittoria dichiarata per accumulo.

La taratura di Rajasekaran è l'ottimizzazione di un prompt su un
insieme di casi etichettati da una persona, cioè un addestramento senza
gradiente, e dell'addestramento eredita il rischio classico. Un valutatore
aggiustato sui casi letti durante la taratura può adattarsi a quei casi, e per
questo i suoi tassi d'errore vanno misurati su casi tenuti da parte. Misurati
fuori dal ciclo, però, i tassi possono sottostimare $\alpha$ dentro il ciclo,
dove chi costruisce si corregge proprio in base a quel valutatore.

I due errori hanno costi diversi. L'errore misurato da $\alpha$ lascia passare
un difetto, che la sessione successiva eredita come lavoro concluso. L'errore
misurato da $\beta$ fa rifare un lavoro buono: senza un limite ai tentativi ne
servono in media $1/(1 - \beta)$, mentre con un limite di $n_{\max}$ tentativi
la voce resta aperta con probabilità $\beta^{n_{\max}}$. Quest'ultima è una
stima ottimistica, perché gli errori dello stesso giudice sullo stesso lavoro
sono correlati.

La {doc}`sezione sulle architetture degli agenti
</Agenti/architetture-e-valutazione>` discute lo stesso strumento, un modello
che giudica un altro modello, dal punto di vista della valutazione, compresa la
sua tendenza a preferire i testi simili ai propri.

Le soglie e il contratto sono due oggetti diversi. I criteri fissi del
valutatore, con punteggi $\sigma_j$ e soglie $\tau_j$, danno la regola
congiuntiva $\text{accetta} \iff \forall j:\ \sigma_j \ge \tau_j$. Questa regola
impedisce a un criterio forte di compensarne uno debole, ed è più severa di una
media pesata. Con $K$ criteri e tassi $\beta_j$ indipendenti, però, un lavoro
buono viene respinto con probabilità $1 - \prod_j (1 - \beta_j)$: con i quattro
criteri e $\beta_j = 0{,}02$ si ottiene circa $0{,}08$, e con ventisette
controlli binari che devono passare tutti, come quelli di un contratto, circa
$0{,}42$. Il contratto di tappa, invece, fissa prima della produzione l'insieme
dei comportamenti da provare, ciascuno con esito sì o no.

Nel caso dei criteri binari, fissare il contratto in anticipo aiuta anche
contro l'indulgenza; il ragionamento, però, va oltre la fonte. Con un criterio
binario riconoscere il difetto equivale a respingere il lavoro, e il valutatore
non può riconoscerlo e poi minimizzarlo. Su un criterio a punteggio, invece,
l'indulgenza agisce su $\sigma_j$, e una soglia fissata in anticipo non la
ferma.

`````

Collaudare da utente, far scrivere il segno «fatto» a chi collauda, tenere il
metro fuori dalla portata di chi viene misurato e tarare chi giudica: sono
queste le difese contro la vittoria dichiarata. Tutte passano per gli strumenti
che l'agente ha a disposizione, dal browser del collaudo al comando che modifica
un file, e quegli strumenti si progettano come un’{doc}`interfaccia fra l'agente
e il computer <gli-strumenti>`.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Chi ha fatto un pezzo tende a dichiararlo «fatto» con sicurezza anche quando è
  mediocre, e un collaudatore nuovo tende a essere troppo buono: per questo il
  segno «fatto» lo mette il collaudo, e il collaudatore va tarato.
- Il collaudo vero monta i pezzi e li usa come li userà il cliente. Due pezzi
  giusti presi da soli possono essere sbagliati insieme, e la prova con un pezzo
  finto non se ne accorge, se il pezzo finto è fatto con le stesse idee di chi
  prova.
- Il collaudatore vede soltanto ciò che i suoi strumenti gli permettono di
  vedere, e ciò che non può provare resta non provato.
- Un rifiuto spiega che cosa rifare. Un errore che si ripete si scrive sul
  cartello, e se si ripete ancora si costruisce una maschera che respinge il
  pezzo sbagliato. Il proprietario pretende le cose che contano, non un certo
  modo di tenere il trapano.
- La dima di collaudo si usa ma non si tocca. Negli esperimenti di notte
  l'artigiano modifica soltanto la ricetta, la prova si fa sempre allo stesso
  modo, e il cambiamento si tiene solo se il risultato migliora. Una prova sola,
  però, può dare un vincitore per caso, e un cartello «non toccare» non è una
  serratura.
- Le istruzioni si provano su pezzi che il collaudatore non ha mai visto,
  facendo attenzione che non diventi né troppo buono né troppo severo; e prima
  di ogni pezzo ci si mette d'accordo per iscritto su come lo si proverà.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- L'autovalutazione è indulgente, e un valutatore separato si tara più
  facilmente di chi costruisce {cite}`rajasekaran2026harness`: a scrivere
  `passes` è l'esito del collaudo, non la dichiarazione dell'agente.
- Dal successo dei test d'unità segue quello del collaudo solo sotto tre
  ipotesi: proprietà vere su tutto il dominio, controfigure fedeli sulle
  interfacce, scomposizione corretta. Il collaudo da capo a capo elimina
  l'ipotesi di fedeltà per ciò che monta, non per ciò che resta simulato, ed è
  limitato da ciò che i suoi strumenti osservano {cite}`young2025harnesses`.
- Un messaggio di rifiuto porta fino a $\log_2(R\,M)$ bit invece di uno. Le
  regole si promuovono dalla documentazione al codice, e le invarianti di
  architettura sono vincoli sul grafo delle dipendenze
  {cite}`lopopolo2026harness`.
- La condizione è $\mathcal{W} \cap \mathcal{V} = \varnothing$, con
  $\mathcal{V}$ privato dell'oggetto verificato; in `autoresearch` la partizione
  è dichiarata e difesa da un'istruzione {cite}`karpathy2026autoresearch`. Il
  cricchetto è una ricerca locale avida, esposta al rumore e all'adattamento ai
  dati di validazione.
- Di un valutatore che è un modello si misurano $\alpha$ e $\beta$ su casi
  tenuti da parte. I criteri fissi con soglie danno una regola congiuntiva,
  mentre il contratto fissa in anticipo i comportamenti da provare.
```

`````
