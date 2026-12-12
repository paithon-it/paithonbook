---
titolo_ricerca: "State space model e attenzione lineare: limiti"
descrizione: "Il quadro d'insieme delle ricorrenze lineari a stato fisso: il
  collo di bottiglia dello stato, i modelli ibridi con l'attenzione e dove va la
  ricerca."
---
# Panorama e limiti

L'attenzione lineare e gli *state space model* partono da punti diversi, ma
arrivano alla stessa famiglia di modelli: le reti ricorrenti lineari con uno
stato di dimensione fissa. Il problema che entrambi affrontano è quello del
{doc}`capitolo sui Transformer </Transformers/overview>`. Nell'attenzione
piena il tempo di calcolo cresce con il quadrato della lunghezza della
sequenza, e la cache, che conserva le chiavi e i valori delle parole già viste,
cresce linearmente con essa: è per questo che le finestre di contesto hanno un
limite. Una rete ricorrente lineare conserva invece uno stato di dimensione
fissa, che aggiorna a ogni parola, e calcola lo stesso risultato in due modi:
in parallelo durante l'addestramento, e in forma ricorrente, con un costo
costante per token, durante la generazione. Restano da confrontare le varianti,
da capire che cosa uno stato di dimensione fissa non può fare, e da vedere come
si aggira questo limite.

## Un'unica famiglia

Tutte queste architetture hanno la stessa memoria: una matrice $\mathbf{S}_t$
di dimensione fissa, che associa chiavi a valori. A ogni parola si scrive nella
matrice la coppia $(\mathbf{k}_t, \mathbf{v}_t)$ con un prodotto esterno, e la
matrice si rilegge con una query $\mathbf{q}_t$, come nella {doc}`sezione dalla
softmax alla ricorrenza </AttenzioneLineare/dalla-softmax-alla-ricorrenza>`.
Prima di ogni scrittura lo stato viene moltiplicato per un fattore, detto
**transizione**, ed [è in questo fattore che sta quasi tutta la differenza fra
un'architettura e l'altra]{.pt-matita}. Da RetNet a Mamba-2 cambiano la forma
del fattore e il fatto che dipenda o no dall'ingresso.

`````{tab} Elementare

Riprendi il foglio-registro della sezione dalla softmax alla ricorrenza. A ogni
parola vi scrivi una voce nuova, fatta di un’etichetta e di un contenuto; per
rileggere presenti un'etichetta, e ricevi indietro il contenuto delle voci la
cui etichetta le somiglia di più. Il foglio ha un numero fisso di caselle, e la
voce nuova non occupa una casella sua: si somma a ciò che c'è già e lascia un
segno in tutte. Prima di sommarla, però, ciò che era già scritto sbiadisce un
poco.

Quasi tutte le architetture dell'attenzione lineare e degli SSM sono varianti
di un solo apparecchio, che ha poche manopole. Il corpo dell'apparecchio non
cambia mai: è una memoria che a ogni parola scrive una voce nuova e rilegge
quelle vecchie. Passare da un'architettura all'altra vuol dire girare tre
manopole, e girando una manopola si migliora una cosa e se ne peggiora
un'altra.

La prima manopola decide **quanto è grande** la memoria. Con più caselle il
foglio contiene più voci senza che si confondano fra loro. Lo svantaggio si fa
sentire a ogni parola: per scrivere e per rileggere bisogna passare per tutte
le caselle, una per una, quindi un foglio più capiente richiede più lavoro.
Quanto lavoro in più dipende dal modo in cui si fanno i calcoli:
un'architettura che li esegue in blocco, come Mamba-2 con la sua pressa, può
usare un foglio molto più grande senza rallentare.

La seconda manopola decide **come sbiadisce** il passato quando arriva una
parola nuova. Si può non sbiadire affatto, sbiadire tutto il foglio della
stessa quantità, sbiadire colonna per colonna, ciascuna al suo ritmo, oppure
cancellare *di mira* soltanto la vecchia voce che sta per essere riscritta.
Sbiadire alleggerisce tutto il foglio senza guardare che cosa si perde, mentre
cancellare di mira mette in ordine una voce sola. Non sbiadire affatto, d'altra
parte, non vuol dire conservare tutto: le caselle sono sempre le stesse, le voci
si accumulano una sopra l'altra, e quante più se ne accumulano, tanto meno
nitida torna ciascuna quando la si rilegge. Anche questa manopola ha il suo
svantaggio, che riguarda la velocità.

Un computer di oggi, infatti, ha migliaia di piccoli operai che lavorano fianco
a fianco, e dà il meglio quando riceve un solo lavoro grande invece di mille
lavori piccoli da fare uno dopo l'altro. Se la regola per sbiadire è semplice e
uguale per tutte le caselle, l'apparecchio elabora in una volta sola tutte le
parole di una pagina e tiene occupati tutti gli operai. Quanto più la regola
tiene conto della singola voce, tanto più quel lavoro unico si spezza in pezzi,
e gli operai rimasti senza un pezzo aspettano fermi. In cambio il registro
resta in ordine, e le riletture sono più precise.

La terza manopola decide se queste scelte sono **fisse**, uguali per ogni
parola, oppure se è la parola stessa a stabilirle, di volta in volta. Una
regola fissa sbiadisce allo stesso modo una data che servirà fra trecento
pagine e un intercalare che non serve a nessuno, perché tiene conto soltanto
del tempo trascorso. Se invece decide la parola, la data resta intatta e
l'intercalare si cancella subito: ciò che si dimentica dipende dal contenuto di
ciò che si è letto. Lo svantaggio è che la scelta va rifatta a ogni parola, e
non si può più preparare una volta per tutte prima di cominciare.

RetNet, GLA, DeltaNet e Mamba-2 sono lo stesso apparecchio con le manopole in
posizioni diverse. Le posizioni, poi, si possono combinare: l'architettura
che sbiadisce tutto in blocco e nello stesso tempo cancella di mira la vecchia
voce si chiama Gated DeltaNet. S4 e Mamba-1 somigliano molto a questo
apparecchio, ma in loro ogni casella sbiadisce a un ritmo tutto suo, che
dipende sia dalla riga sia dalla colonna, e nessuna posizione delle manopole lo
riproduce. Per entrare nell'apparecchio, Mamba-2 ha rinunciato a questi ritmi
individuali.

`````

`````{tab} Superiore

Sia lo stato una matrice $\mathbf{S}_t \in \mathbb{R}^{d\times d}$, una memoria
che associa chiavi a valori. In essa si scrive con un prodotto esterno e si
legge con una proiezione:

$$
\mathbf{S}_t = \mathbf{S}_{t-1}\, (\text{transizione}_t) + \mathbf{v}_t\, \mathbf{k}_t^\top,
\qquad
\mathbf{o}_t = \mathbf{S}_t\, \mathbf{q}_t,
$$

dove $\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t$ sono la query, la chiave e il
valore del token $t$ (gli stessi introdotti per l'attenzione dei Transformer),
e $\mathbf{v}_t \mathbf{k}_t^\top$ è la nuova coppia scritta in memoria.

Si noti che la transizione moltiplica lo stato a destra, e che il lato non è
indifferente. Lo stato è fatto di colonne indicizzate dalle chiavi, quindi un
fattore a destra agisce sui canali di chiave; per la stessa ragione
$\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$, a destra, cancella la
traccia lasciata da $\mathbf{k}_t$. A sinistra lo stesso fattore agirebbe
invece sui canali dei valori, che è un'operazione diversa. Nelle sezioni su
{doc}`S4 </StateSpaceModel/dai-sistemi-dinamici-a-s4>` e su {doc}`Mamba
</StateSpaceModel/mamba>` la transizione compariva a sinistra,
$\mathbf{h}_t = \bar{\mathbf{A}}\mathbf{h}_{t-1} + \dots$, ma le due scritture
non si contraddicono: lì lo stato era il vettore colonna $\mathbf{h}$ di un
singolo canale, cioè una riga di $\mathbf{S}$ trasposta, e la trasposizione
scambia i due lati. Il lato è indifferente in un caso solo, quello di un fattore
scalare come l’$\alpha_t$ di Mamba-2, che commuta con qualunque matrice.

Prima di passare agli assi di progetto, confrontiamo i costi. Consideriamo una
sequenza di lunghezza $L$ con $D$ canali e uno stato di dimensione $N$ per
canale, e contiamo il solo nucleo, senza le proiezioni lineari, che pesano allo
stesso modo in tutti i casi:

| | addestramento | un token in generazione | memoria in generazione |
| :--- | :--- | :--- | :--- |
| attenzione softmax | $O(L^2 D)$ | $O(LD)$ | $O(LD)$ (la cache) |
| S4 (LTI, convoluzione) | $O(DL\log L)$, più il filtro in $\tilde{O}(D(N+L))$ | $O(DN)$ | $O(DN)$ |
| Mamba (scan selettivo) | $O(LDN)$ | $O(DN)$ | $O(DN)$ |
| Mamba-2 (SSD a blocchi) | $O(LDN)$, quasi tutto in prodotti di matrici | $O(DN)$ | $O(DN)$ |

Mamba e Mamba-2 hanno costi dello stesso ordine: il secondo non esegue meno
operazioni, ma le esegue sui tensor core, e per questo può usare un $N$ più
grande di un ordine di grandezza. La tabella dice perciò come cresce il
costo, non quale modello sia più veloce: questo dipende dalle costanti e
dall'hardware.

Le architetture della famiglia si distinguono lungo tre assi di progetto, e su
ciascuno ogni scelta ha vantaggi e svantaggi.

**1. La dimensione dello stato.** È il valore di $d$ o, per gli SSM, la
dimensione $N$ dello stato per canale. Uno stato più grande è una memoria più
capiente, in cui più coppie chiave-valore trovano posto senza interferire, ma
richiede più calcolo e più memoria a ogni passo: $O(d^2)$ per l'aggiornamento.
Da questo asse dipende la capacità della memoria.

**2. La struttura della transizione.** È ciò che caratterizza davvero ciascuna
architettura. La tabella unificante della {doc}`sezione sulla scrittura in
memoria </AttenzioneLineare/scrivere-nella-memoria>` ordinava le transizioni
dalla struttura più semplice alla più ricca:

$$
\underbrace{\mathbf{I}}_{\text{lin. attn}}
\;\to\;
\underbrace{\alpha_t \mathbf{I}}_{\text{RetNet, Mamba-2}}
\;\to\;
\underbrace{\mathrm{Diag}(\boldsymbol{\alpha}_t)}_{\text{GLA}}
\;\to\;
\underbrace{\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top}_{\text{DeltaNet}}
\;\to\;
\underbrace{\alpha_t\,(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)}_{\text{Gated DeltaNet}}
$$

dove l’**oblio**, il fattore che stabilisce quanta parte dello stato si
conserva, è compreso fra $0$ e $1$ e cambia forma lungo la fila. Dove
moltiplica l'identità è lo scalare $\alpha_t$, un numero solo; dentro
$\mathrm{Diag}$ è il vettore $\boldsymbol{\alpha}_t \in (0,1)^d$, con un valore
per canale, e il grassetto serve a distinguere le due grandezze. Il
coefficiente $\beta_t \in (0,1)$ è invece la forza di scrittura della delta
rule, e nelle due transizioni che la usano moltiplica anche il termine di
scrittura, che diventa $\beta_t\, \mathbf{v}_t \mathbf{k}_t^\top$.

La fila parte dall'accumulo puro (l'identità, che non dimentica nulla) e passa
al decadimento scalare uniforme, poi a quello diagonale per canale, poi alla
correzione mirata di Householder, che *cancella* la vecchia associazione prima
di scrivere la nuova. L'ultimo gradino combina due di queste idee, il
decadimento globale *più* la correzione mirata, ed è il Gated DeltaNet
{cite}`yang2024gateddelta`.

Non si tratta, però, di una scala regolare. I primi tre gradini sono annidati,
nel senso che ciascuno contiene il precedente come caso particolare. Il
decadimento diagonale e la correzione mirata di Householder sono invece
capacità complementari, e il Gated DeltaNet unisce la seconda al decadimento
*scalare*, lasciando fuori quello per canale; i suoi due casi limite sono
discussi nella {doc}`sezione sulla scrittura in memoria
</AttenzioneLineare/scrivere-nella-memoria>`.

Lungo tutta la catena vale lo stesso compromesso: una transizione più
complessa, e via via più difficile da parallelizzare, in cambio di un *recall*
più preciso. Il guadagno riguarda il *recall*, non lo *state tracking*, cioè la
capacità di seguire lo stato di un automa a stati finiti mentre si leggono i
simboli. Grazzi e colleghi {cite}`grazzi2025unlocking` dimostrano che una
ricorrenza lineare a precisione finita, le cui transizioni hanno autovalori
tutti positivi, non risolve nemmeno la parità: non sa dire se in una stringa di
bit gli uni sono in numero pari o dispari. Con gli intervalli dichiarati per
$\alpha_t$ e $\beta_t$, ogni gradino della fila si trova in questa condizione.
Il rimedio richiede una modifica minima: $\beta_t \in [0,2]$ invece di $[0,1]$,
con chiavi di norma unitaria, in modo che l'autovalore
$1-\beta_t\lVert\mathbf{k}_t\rVert^2$ possa scendere fino a $-1$ (e, per Mamba,
$\bar a_t \in (-1,1)$).

Se le transizioni sono prodotti di fattori di questo tipo, ciascuno con
autovalori in $[-1,1]$, una pila di ricorrenze lineari con tanti strati quanti
ne richiede l'automa riconosce qualunque linguaggio regolare. Una transizione
triangolare a elementi reali, invece, non basta per contare modulo $3$: serve
un autovalore non reale. Lo stesso segno meno, insieme a una transizione che
copia una colonna dello stato su un'altra, è all'origine della capacità di
*state tracking* di RWKV-7, mentre Mamba-3 ottiene l'autovalore non reale con
le rotazioni.

Lo stesso limite ha anche una formulazione nella teoria della complessità. A
precisione logaritmica e con un numero fisso di strati, gli SSM di S4
(transizione costante) e di Mamba (transizione diagonale) calcolano soltanto
funzioni in $\mathsf{TC}^0$, e se $\mathsf{TC}^0 \neq \mathsf{NC}^1$ non
possono comporre permutazioni di cinque elementi (il problema della parola nel
gruppo $S_5$, che è $\mathsf{NC}^1$-completo) {cite}`merrill2024illusion`. La
{doc}`sezione sulle architetture lineari
</AttenzioneLineare/architetture-lineari>` riprende questo quadro.

**3. Il grado di dipendenza dai dati.** La transizione può essere fissa,
scelta a priori e uguale per ogni token, come il $\gamma$ di RetNet o il
decadimento della RWKV-4, oppure dipendente dai dati e generata dall'ingresso
token per token, come in GLA, DeltaNet e Mamba {cite}`gu2023mamba`. La
dipendenza dai dati rende possibile il *ragionamento basato sul contenuto*: il
modello decide che cosa conservare e che cosa lasciar cadere in base a *ciò che
legge*, e non soltanto in base al tempo trascorso.

Gli SSM non rientrano tutti in questa mappa allo stesso modo. Mamba-1 non si
lascia scrivere nella forma $\mathbf{S}_{t-1}(\text{transizione}_t)$. Il suo
decadimento $\exp(\Delta_{t,c}\, a_{c,n})$ ha un passo per canale del valore e
un autovalore per dimensione dello stato. Ne risulta un gate pieno, applicato
elemento per elemento, $\mathbf{S}_t = \mathbf{G}_t \odot \mathbf{S}_{t-1} +
\dots$, più ricco anche di quello di GLA, e nessun fattore a destra lo
riproduce {cite}`yang2024gla`. Un fattore a destra, infatti, agisce sulle
colonne ed è uguale per tutte le righe, mentre qui il decadimento cambia da
riga a riga, cioè da canale a canale, attraverso $\Delta_{t,c}$. Per la stessa
ragione resta fuori S4, dove ogni canale ha il proprio passo $\Delta_c$ (e,
nella forma originale, una transizione piena, normale più basso rango).

È a questa ricchezza che Mamba-2 rinuncia per tornare ai prodotti di matrici.
La dualità stato-attenzione (SSD) di Mamba-2 {cite}`dao2024mamba2`, vista nella
{doc}`sezione sulla dualità </StateSpaceModel/dualita-e-mamba-2-3>`, dimostra
che un SSM con transizione scalare per identità ($\alpha_t \mathbf{I}$) calcola
la stessa funzione di un'attenzione lineare mascherata. È il gradino del
decadimento scalare, raggiunto partendo dai sistemi dinamici invece che
dall'attenzione. Le due famiglie si incontrano su quel gradino, e fuori da lì
restano affini ma distinte.

`````

## Il collo di bottiglia dello stato fisso

[Il limite è strutturale: uno stato di dimensione fissa non può contenere una
quantità di informazione che cresce con la lunghezza del contesto]{.pt-matita}.
Se ne vedono gli effetti quando bisogna ritrovare alla lettera, in un contesto
lunghissimo, un dettaglio letto centinaia di pagine prima. Nella letteratura
questo compito si chiama *recall associativo esatto*: data una chiave,
restituire il valore che le era stato associato.

```{figure} ../figures/interferenza-da-subito.svg
:name: fig-interferenza-da-subito
:alt: "Due grafici affiancati, sullo stesso foglio-registro da 32 caselle. A sinistra, due riletture messe a confronto con delle barre: dopo 8 voci scritte la voce cercata pesa 1,00 e le briciole delle altre 0,46; dopo 32 voci, cioè tante quante le caselle, la voce cercata pesa sempre 1,00 e le briciole 0,98, cioè altrettanto. A destra, la stessa misura per ogni numero di voci da 1 a 64: una curva che sale da 0,00 e attraversa la riga orizzontale del pari poco dopo le 32 voci. La curva non ha nessun gradino e nessun ginocchio: comincia a salire dalla prima voce scritta. Due punti marcati la segnano a 8 e a 32 voci, e un trattino verticale scende dal secondo."
:width: 100%

Il degrado non aspetta che il foglio sia pieno. Scritte otto voci in un foglio
da trentadue caselle, le briciole delle altre pesano già quasi la metà del
valore che si cercava; scritte trentadue voci, cioè tante quante le caselle,
pesano altrettanto. A destra la stessa misura per ogni numero di voci: una
curva che sale dalla prima, senza nessun ginocchio a segnare una soglia.
```

`````{tab} Elementare

La differenza fra i due tipi di memoria è quella fra un quaderno di appunti e
una biblioteca. Il quaderno è il foglio-registro che conosci già, con il suo
numero fisso di caselle. La biblioteca è l'attenzione piena dei Transformer:
conserva *ogni* parola letta, e quando le chiedi «che cosa diceva quella frase
di pagina 900?» va allo scaffale e la ritrova alla lettera. Il suo costo, però,
è doppio: il primo è lo spazio, perché la biblioteca cresce senza fine, con un
ripiano per ogni pagina.
Il secondo, che pesa di più, è il lavoro: ogni pagina nuova va confrontata con
tutte quelle già sugli scaffali, e così un libro lungo il doppio non richiede
il doppio del lavoro, ma il quadruplo. È il costo quadratico che si voleva
evitare.

Le ricorrenze lineari, invece, sono un quaderno di appunti di spessore fisso. A
ogni pagina che leggi aggiorni i tuoi appunti: riassumi, sovrascrivi, cancelli
il vecchio per far posto al nuovo. Gli appunti diventano meno precisi fin
dall'inizio, di poco a ogni pagina, finché l'imprecisione accumulata diventa
troppo grande per la domanda che stai facendo. Quando le voci accumulate sono
più o meno tante quante le caselle, ciò che rileggi è per metà la voce che
cercavi e per metà briciole di tutte le altre.
La {numref}`fig-interferenza-da-subito` riporta il calcolo, e mostra che
l'interferenza cresce già molto prima di quel punto.

Il quaderno costa pochissimo: resta sempre dello stesso spessore per quante
pagine tu legga. Per lo stesso motivo non può contenere tutto: se dopo
mille pagine ti si chiede di citare a memoria una frase precisa di pagina 900,
il quaderno ti restituisce il senso generale, ma non le parole esatte, perché
hai riassunto quelle pagine invece di trascriverle.

Questo limite si misura con due prove costruite apposta. Si può nascondere una
frase in un testo lunghissimo e chiedere di ritrovarla alla lettera (è *l'ago
nel pagliaio*), oppure riempire la memoria con centinaia di coppie nome-numero
e chiedere all'improvviso il numero di un nome qualsiasi. La prova più comune,
indovinare la parola successiva, non rivela il limite: lì un modello a
quaderno riesce perfino meglio di un modello a biblioteca della stessa
dimensione, eppure sbaglia quando gli chiedi di ricopiare una pagina.

Non tutti i quaderni, però, sono tenuti allo stesso modo. Chi cancella la voce
vecchia prima di scrivere quella nuova, invece di lasciare che le scritte si
sovrappongano, conserva nello stesso quaderno molte più informazioni
leggibili. In questo modo sposta più avanti la pagina in cui
il quaderno entra in crisi, ma non la elimina: lo spessore resta quello, e
prima o poi arriva la domanda a cui il quaderno non sa rispondere. Il
compromesso è questo: una memoria che costa poco e non cresce, in cambio
della rinuncia a ricordare alla lettera ogni singolo dettaglio.

`````

`````{tab} Superiore

La ragione è un limite di capacità d'informazione. Uno stato
$\mathbf{S} \in \mathbb{R}^{d\times d}$ ha un numero finito di gradi di
libertà e, come osservato già nel lavoro sui *fast weight programmer*
{cite}`schlag2021linear`, in dimensione $d$ non esistono più di $d$ direzioni
mutuamente ortogonali.

Questo limite va interpretato con cura, perché la lettura più comoda è anche
quella sbagliata: suggerisce una soglia sotto la quale non succede nulla,
mentre l'interferenza fra le associazioni non aspetta nessuna soglia per
comparire. Come si è visto nella {doc}`sezione dalla softmax alla ricorrenza
</AttenzioneLineare/dalla-softmax-alla-ricorrenza>`, con chiavi casuali il
*crosstalk* cresce fin dall'inizio, come $\sqrt{N/d}$, dove $N$ è il numero di
coppie scritte. In questa formula, e nel limite di Arora e colleghi sul recall
associativo, $N$ conta le coppie, e non va confuso con la dimensione dello
stato di un SSM, che porta la stessa lettera. Intorno a $N \approx d$ il
*crosstalk* è ormai grande quanto il valore che si sta cercando. Non esiste
un punto in cui la memoria «si riempie», ma un degrado continuo, che a
un certo punto diventa intollerabile per il compito da svolgere.

L'attenzione piena non ha questo tetto. La sua «memoria» è la KV cache, che
conserva tutte le coppie chiave-valore dei token passati e per questo cresce
linearmente con la lunghezza; ed è questa crescita a rendere quadratico il
costo complessivo.

Questo divario si misura con i benchmark di recall. Nel *needle in a haystack*
si nasconde un fatto preciso (l'ago) in un contesto molto lungo (il pagliaio) e
si chiede al modello di recuperarlo alla lettera. In **MQAR** (*Multi-Query
Associative Recall*) {cite}`arora2023zoology` si presentano al modello molte
coppie chiave-valore e lo si interroga su chiavi arbitrarie. In questi compiti
la dimensione dello stato diventa il collo di bottiglia, e il limite non è
soltanto osservato, ma dimostrato: qualunque modello ricorrente che legga
l'ingresso in modo causale ha bisogno di uno stato di $\Omega(N)$ bit per
risolvere MQAR con $N$ coppie {cite}`arora2024based`. Ne segue che uno stato
di dimensione fissa fallisce oltre una certa quantità di coppie, qualunque sia
la sua transizione; l'attenzione, che conserva $O(N)$ coppie nella cache,
risolve invece il compito con un numero costante di strati.

Per la copia vale un limite analogo. Un modello a stato fisso con
$|\mathcal{S}|$ stati possibili, chiamato a copiare una stringa di $L$ simboli
estratti a caso da un alfabeto $\Sigma$, sbaglia con probabilità maggiore di
$1 - |\mathcal{S}|/|\Sigma|^{L}$, mentre un Transformer a due strati copia
stringhe di lunghezza esponenziale nel numero delle sue teste
{cite}`jelassi2024repeat`.

Nei modelli addestrati il divario emerge nella copia e nella ricerca nel
contesto più che nella perplessità: Mamba ha sul Pile una perplessità più bassa
di Pythia di pari dimensione, ma perde nettamente quando deve copiare un testo
o ritrovare un numero in un elenco. I progressi nella transizione aiutano: la
delta rule di DeltaNet, che *riscrive* invece di accumulare, sposta in avanti
la frontiera perché usa meglio lo spazio disponibile. Non spostano però il
tetto: finché lo stato ha dimensione fissa, nel recupero esatto su contesti
sufficientemente lunghi l'attenzione piena resta superiore. Su quel terreno
conviene affiancarla, invece di sostituirla.

`````

## Il meglio dei due mondi: gli ibridi

Sul recall esatto prevale l'attenzione piena, sul costo prevalgono le
ricorrenze lineari. Un modello è una pila di strati, e ogni strato ha la sua
memoria: la KV cache negli strati di attenzione, uno stato di
dimensione fissa negli altri. [Niente impedisce, quindi, di mescolare strati
dei due tipi: pochi strati di attenzione dove serve ritrovare un dettaglio
preciso, e molti strati lineari o SSM per il resto]{.pt-matita}. Le
architetture costruite così si chiamano **ibride**, e ricorrono in gran parte
dei lavori recenti. Il costo quadratico non sparisce, ma riguarda soltanto una
minoranza di strati e, finché il contesto non diventa smisurato, pesa poco sul
totale.

`````{tab} Elementare

Un modello è una squadra di lettori che si passano il testo, e ognuno di loro
ha la sua memoria. Se dai a tutti una biblioteca, la squadra ricorda ogni
parola, ma sostiene il costo di tante biblioteche; se dai a tutti un quaderno,
la squadra è leggera, ma nessuno sa citare alla lettera. La squadra mista dà la
biblioteca a pochi lettori, quelli che servono quando bisogna ritrovare la
citazione esatta, e il quaderno a tutti gli altri, che seguono il filo del
discorso a basso costo. Le architetture ibride sono organizzate in questo modo:
qualche strato conserva tutto e ricorda alla lettera, gli altri hanno una
memoria costante.

Sono costruiti così Jamba, un modello di linguaggio dell'azienda AI21 Labs, e
Samba, di Microsoft, tutti e due del 2024. Esistono poi versioni miste di
architetture già incontrate, come quelle del Gated DeltaNet e di Mamba-2. In
Samba la divisione dei compiti riguarda anche il tempo: i lettori con la
biblioteca tengono sugli scaffali soltanto le ultime pagine, e per ciò che è
più lontano si affidano ai quaderni dei compagni.

Restano però due limiti che la squadra mista non elimina. Le biblioteche non
sono abolite, sono soltanto ridotte a poche, e se il testo si allunga a
dismisura quelle poche tornano a confrontare ogni pagina con tutte le altre,
e ricompare il lavoro che si voleva evitare. Sulla citazione alla lettera,
poi, la squadra mista non supera sempre una squadra di sole biblioteche: ci
arriva vicino, con una frazione del costo, e nelle prove più ampie sui compiti
di tutti i giorni ottiene perfino risultati migliori. Poiché i due tipi di
memoria riescono bene in cose diverse, conviene tenerli insieme.

`````

`````{tab} Superiore

L'idea compare in gran parte dei lavori recenti, e i loro autori dichiarano da
chi l'hanno presa: quelli del Gated DeltaNet scrivono di seguire Griffin e
Samba, quelli di Mamba-2 citano Jamba. Del resto, è un'idea più vecchia di
Mamba: già H3, fra il 2022 e il 2023, con due soli strati di attenzione
superava il Transformer sullo stesso corpus {cite}`fu2023h3`.

Jamba (AI21 Labs, 2024) intercala strati di attenzione e strati Mamba nel
rapporto 1:7, con esperti selettivi (*mixture-of-experts*) a strati alterni.
Ha 52 miliardi di parametri, di cui 12 attivi per token, e gestisce contesti
fino a 256 mila token con una KV cache otto volte più piccola di
quella di un Transformer comparabile {cite}`lieber2024jamba`. Samba
{cite}`ren2024samba` (Microsoft, 2024; ICLR 2025) combina strati Mamba con
strati di attenzione a finestra scorrevole (*sliding-window attention*):
l'attenzione locale copre il contesto vicino, Mamba conserva la memoria a
lungo raggio, e insieme estrapolano a lunghezze molto superiori a quella di
addestramento. Lo stesso schema compare come variante ibrida sia del Gated
DeltaNet {cite}`yang2024gateddelta`, combinato con attenzione a finestra
scorrevole o con strati Mamba-2, sia di Mamba-2 {cite}`dao2024mamba2`.
L'articolo di Mamba-2 studia esplicitamente l'aggiunta di pochi strati di
attenzione a una pila di strati SSM, e trova la proporzione migliore intorno al
10% di strati di attenzione.

Tutti questi lavori vanno nella stessa direzione, e la conclusione che se ne
trae è più solida, e più modesta, di «l'ibrido vince sempre». I due tipi di
strato hanno punti di forza complementari, il recall alla lettera l'uno, il
costo e la memoria costanti l'altro, e i confronti controllati indicano che
conviene mescolarli in proporzione sbilanciata. Nello studio più ampio, a 8
miliardi di parametri e 3,5 mila miliardi di token di addestramento, un ibrido
con il 43% di strati Mamba-2, il 7% di attenzione e il 50% di MLP supera il
Transformer di pari dimensione in tutti e dodici i compiti standard provati, di
2,65 punti in media. I modelli Mamba puri, invece, restano indietro nei compiti
in cui serve copiare o imparare dal contesto {cite}`waleffe2024empirical`. Per
questo lo schema ricompare, con dosaggi diversi, in architetture per il resto
lontanissime fra loro.

`````

## Dove sta andando

[Gli SSM e le ricorrenze lineari non hanno sostituito
l'attenzione]{.pt-matita}. Sui contesti lunghi e in generazione richiedono meno
tempo e meno memoria, ma nella copia e nel recall esatto restano indietro, e per
questo le versioni più riuscite sono ibride.

Un modello a stato fisso conviene anzitutto sui contesti molto lunghi, dove il
costo quadratico dell'attenzione piena diventa proibitivo. In generazione,
poi, non ha la KV cache che in un Transformer cresce a ogni parola
prodotta: mentre scrive, il modello occupa la stessa memoria con cui è
partito, e la differenza si avverte quando lo stesso modello serve molti
utenti in parallelo. Il suo ambito naturale sono i flussi continui
(*streaming*), in cui i dati arrivano senza fine e non si può rileggere tutto a
ogni passo. Anche sui dispositivi con
poca memoria, come i telefoni, un'occupazione fissa e prevedibile vale più di
qualche punto di qualità nel recall esatto.

La {doc}`sezione sulle tendenze future </Transformers/tendenzefuture>` del
capitolo sui Transformer avvertiva che in questo campo le previsioni
invecchiano in fretta. Già lì, fra le direzioni di ricerca, gli *state space
model* comparivano come la linea che riporta in uso le idee ricorrenti dove
l'attenzione costa troppo. La lezione è però più generale: nessuna
architettura ha vinto per sempre. Chi conosce le idee semplici su cui queste
architetture si fondano (una memoria in cui ogni parola scrive una coppia
chiave-valore, un criterio per decidere che cosa dimenticare, due forme dello
stesso calcolo) riconoscerà lo stesso scheletro anche sotto il prossimo nome di
successo.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Una sola famiglia: l'attenzione lineare (RetNet, GLA, DeltaNet, le versioni
  recenti di RWKV e la cella di xLSTM che tiene la memoria a griglia) e Mamba-2
  sono lo stesso apparecchio: una memoria di dimensione fissa che a ogni
  parola scrive una voce nuova e rilegge quelle vecchie. Ognuno di questi
  modelli si addestra guardando tutta la sequenza insieme, in parallelo, e
  genera una parola alla volta con una memoria che non cresce mai. S4 e Mamba-1
  somigliano molto a questo apparecchio, ma in loro ogni casella sbiadisce a un
  ritmo tutto suo, e nessuna posizione delle manopole lo riproduce.
- Tre manopole di progetto. La prima stabilisce quanto è grande la memoria
  (cioè la sua capacità). La seconda stabilisce come sbiadisce il passato
  quando arriva una parola nuova: non dimenticare nulla, sbiadire tutto in
  blocco, sbiadire colonna per colonna, oppure cancellare di mira la vecchia
  voce che sta per essere riscritta. La terza stabilisce se queste scelte sono
  fisse per ogni parola oppure decise dalla parola stessa, e in questo secondo
  caso diventa possibile il ragionamento basato sul contenuto. Sbiadire e
  cancellare di mira fanno cose diverse, e un'architettura, il Gated DeltaNet,
  le usa tutte e due insieme: è DeltaNet con in più lo sbiadire in blocco.
- La dualità di Mamba-2 {cite}`dao2024mamba2` dimostra che uno *state space
  model* che sbiadisce tutto in blocco esegue lo stesso calcolo di una
  particolare attenzione lineare. Questa attenzione guarda soltanto
  all'indietro, e dà sempre meno peso alle parole man mano che si
  allontanano: lo sbiadire è incorporato nel modo stesso in cui guarda. Le due
  famiglie si incontrano in quel punto, e fuori da lì restano parenti.
- Il limite: una memoria che non cresce è un quaderno di appunti, non una
  biblioteca. Va benissimo per seguire il senso del discorso, ma se dopo mille
  pagine chiedi di citare alla lettera una frase di pagina 900, il quaderno non
  ce l'ha: l'aveva riassunta, non trascritta. L'attenzione
  piena conserva ogni parola letta e su quel compito resta superiore, a costo di
  uno scaffale che cresce senza fine. Lo si misura con due prove costruite
  apposta: nascondere una frase in un testo lunghissimo e chiedere di
  ritrovarla (è *l'ago nel pagliaio*), e riempire la memoria di centinaia di
  coppie nome-numero per poi chiedere all'improvviso il numero di un nome
  qualsiasi. Indovinare la parola successiva, invece, non lo rivela.
- Gli ibridi sono lo schema che ricorre in gran parte dei lavori recenti: pochi
  strati di attenzione piena (quelli con la biblioteca, che ritrovano la
  citazione esatta quando serve) alternati a molti strati a memoria fissa
  (quelli con il quaderno, che seguono il filo a basso costo). Nelle prove più
  ampie la squadra mista supera quella di sole biblioteche sui compiti di tutti
  i giorni. Sono costruiti così Jamba {cite}`lieber2024jamba`, Samba
  {cite}`ren2024samba` e le varianti ibride di Gated DeltaNet
  {cite}`yang2024gateddelta` e Mamba-2.
- In prospettiva, le ricorrenze lineari non hanno sostituito l'attenzione, ma
  le si affiancano. Danno il meglio sui testi lunghissimi quando non serve
  ritrovare una frase alla lettera, quando la memoria deve restare costante, sui
  dati che arrivano in un flusso continuo e sui dispositivi con poca memoria.
  Nessuna architettura ha vinto per sempre, e chi conosce le idee semplici su
  cui si fondano riconosce lo stesso scheletro sotto ogni nuovo nome.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Una sola famiglia: l'attenzione lineare (RetNet, GLA, DeltaNet, RWKV dalla
  v5, la cella mLSTM di xLSTM) e gli *state space model* a transizione scalare
  (Mamba-2) sono tutte RNN lineari a stato fisso, $\mathbf{S}_t =
  \mathbf{S}_{t-1}\, (\text{transizione}_t) + (\text{scrittura}_t)$, con
  lettura $\mathbf{o}_t = \mathbf{S}_t \mathbf{q}_t$. Si addestrano in
  parallelo, e in inferenza procedono in modo ricorrente, con memoria costante
  per token. Restano fuori le due eccezioni messe da parte nella sezione sulle
  architetture lineari: la RWKV-4, il cui stato è un vettore per canale, e la
  cella sLSTM, che il mescolamento fra celle rende ricorrente e non
  parallelizzabile. Restano fuori anche S4 e Mamba-1, che sono RNN lineari ma
  hanno un decadimento che cambia da canale a canale (per Mamba-1 un gate
  elemento per elemento, $\mathbf{S}_t = \mathbf{G}_t \odot \mathbf{S}_{t-1} +
  \dots$), e che nessun fattore a destra riproduce; è Mamba-2 a riportare l'SSM
  in questa forma.
- Tre assi di progetto. Il primo è la dimensione dello stato (la capacità). Il
  secondo è la struttura della transizione, $\mathbf{I} \to \alpha_t \mathbf{I}
  \to \mathrm{Diag}(\boldsymbol{\alpha}_t) \to \mathbf{I}-\beta_t \mathbf{k}_t
  \mathbf{k}_t^\top \to \alpha_t(\mathbf{I}-\beta_t \mathbf{k}_t
  \mathbf{k}_t^\top)$, via via più ricca; la fila però non è una scala in cui
  ogni gradino contiene il precedente: il decadimento per canale e la
  cancellazione mirata fanno cose diverse, e l'ultimo gradino unisce la
  cancellazione mirata al decadimento globale, non a quello per canale. Il
  terzo è il grado di dipendenza dai dati: la transizione è fissa o generata
  dall'ingresso, e nel secondo caso rende possibile il ragionamento basato sul
  contenuto.
- La dualità SSD di Mamba-2 {cite}`dao2024mamba2` dimostra che un SSM a
  transizione scalare ($\alpha_t \mathbf{I}$) calcola la stessa funzione di
  un'attenzione lineare mascherata: le due famiglie si incontrano su quel
  gradino, e fuori da lì restano distinte.
- Il limite: uno stato di dimensione fissa è un collo di bottiglia per il
  *recall associativo esatto* su contesti lunghissimi, e non perché si riempia
  oltre una certa soglia. L'interferenza fra le associazioni cresce fin
  dall'inizio, come $\sqrt{N/d}$, e intorno a $N\approx d$ coppie scritte è
  grande quanto il valore cercato. L'attenzione piena, che conserva ogni token
  nella KV cache, resta superiore, a costo del calcolo quadratico, nel recupero
  alla lettera (benchmark *needle in a haystack*, MQAR) e nella copia (errore
  $> 1 - |\mathcal{S}|/|\Sigma|^L$ per uno stato con $|\mathcal{S}|$
  configurazioni). La perplessità non rivela questo divario.
- Gli ibridi sono lo schema che ricorre in gran parte dei lavori recenti: pochi
  strati di attenzione piena alternati a molti strati lineari o SSM (Jamba
  {cite}`lieber2024jamba`, Samba {cite}`ren2024samba`, le varianti ibride di
  Gated DeltaNet {cite}`yang2024gateddelta` e Mamba-2). Gli strati di
  attenzione forniscono il recall esatto dove serve, gli altri tengono basso il
  costo per il resto. Jamba adotta un rapporto 1:7, Mamba-2 trova la
  proporzione migliore intorno al 10% di attenzione, e a 8 miliardi di
  parametri un ibrido con il 7% di attenzione supera il Transformer in dodici
  compiti su dodici {cite}`waleffe2024empirical`.
- In prospettiva, le ricorrenze lineari non hanno sostituito l'attenzione, ma
  le si affiancano. I loro punti di forza sono il contesto lunghissimo quando
  non serve il recall alla lettera, l'inferenza a memoria costante, lo
  streaming e i dispositivi con poca memoria. Nessuna architettura ha vinto per
  sempre, e chi conosce le idee semplici su cui si fondano riconosce lo stesso
  scheletro sotto ogni nuovo nome.
```

`````

Il percorso dall'attenzione lineare agli SSM lascia una mappa e un limite. La
mappa è quella delle ricorrenze lineari a stato fisso, su cui l'attenzione
lineare e gli SSM si incontrano. Queste ricorrenze si distinguono per la forma
della transizione, per la dimensione dello stato e per quanto dipendono dai
dati. Il limite è che uno stato di dimensione fissa non restituisce alla
lettera tutto ciò che ha letto: per questo l'attenzione piena resta il termine
di paragone, e le versioni più usate sono ibride. Il capitolo su
{doc}`Visione e linguaggio
</VisioneLinguaggio/overview>` affronta un'altra materia, e si chiede come far
incontrare in una stessa rete le parole di una lingua e i puntini di luce di
un'immagine.
