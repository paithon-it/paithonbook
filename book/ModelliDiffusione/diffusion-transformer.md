---
titolo_ricerca: "Diffusion Transformer (DiT) e diffusione video"
descrizione: "Come si sostituisce la U-Net con un Transformer: patchify,
  condizionamento adaLN-zero, scalabilità, diffusione sui video e il passaggio a
  MM-DiT."
---
# Quando la diffusione incontra i Transformer: DiT

In tutti i modelli di diffusione incontrati finora, dal DDPM del 2020 allo
Stable Diffusion del 2022, la rete che stima il rumore è una U-Net
{cite}`ronneberger2015u`. È un'architettura nata nel 2015 a Friburgo per
segmentare cellule al microscopio, come ricordiamo dalla {doc}`sezione su
detection e segmentazione </VisioneArtificiale/detection-segmentazione>`. Per
anni nessuno l'ha sostituita. Le si sono aggiunti alcuni strati di attenzione e
le si è fornito il numero del passo, ma la struttura è rimasta quella pensata
per il microscopio: osserva l'immagine sempre più da lontano, poi si riavvicina
fino al dettaglio, e unisce le due fasi con collegamenti diretti.

Le prime alternative si cercano nel 2022. A settembre Fan Bao e colleghi
propongono U-ViT, un Transformer che riceve come token le porzioni
dell'immagine e, insieme a queste, il numero del passo e la richiesta da
soddisfare. Della U-Net,
U-ViT conserva soltanto i collegamenti lunghi fra l'inizio e la fine della
rete {cite}`bao2023all`. Alla fine dello stesso anno William Peebles, allora
dottorando a Berkeley, e Saining Xie, professore alla New York University,
pongono la domanda nella forma più netta: la U-Net serve *davvero*? Oppure
anche qui vale il titolo dell'articolo che nel 2017, nella traduzione
automatica, aveva segnato l'abbandono delle reti ricorrenti, *attention is all
you need* {cite}`vaswani2017attention`? La loro risposta si chiama **DiT**,
*Diffusion Transformer* {cite}`peebles2023scalable`, ed è presentata alla
International Conference on Computer Vision del 2023. L'importanza del lavoro
si misura da ciò che è seguito: poco più di un anno dopo lo stesso Peebles,
insieme a Tim Brooks, guida un progetto chiamato Sora.

## Patchify: affettare il latente in tessere come parole

DiT conserva l'impianto della diffusione latente di {doc}`Stable Diffusion
</ModelliDiffusione/stable-diffusion>`: un VAE comprime
l'immagine in un latente $\mathbf{z}$ più piccolo, e il processo di rumore
lavora su $\mathbf{z}$, non sui pixel {cite}`rombach2022high`. Cambia soltanto
la rete $\boldsymbol{\epsilon}_\theta(\mathbf{z}_t, t)$ che a ogni passo stima
il rumore, e al posto della U-Net c'è un Transformer. L'obiettivo di
addestramento e il campionatore restano identici.

Un Transformer, però, elabora sequenze di vettori, i token, mentre il latente è
un tensore $4\times32\times32$ organizzato in una griglia. Per passare da una
forma all'altra si usa il procedimento del Vision Transformer, incontrato nel
{doc}`capitolo sui Transformer </Transformers/overview>`
{cite}`dosovitskiy2021image`: la griglia si divide in tessere quadrate, dette
*patch*, e ciascuna tessera diventa un token.

`````{tab} Elementare

La scheda dell'archivista è la stessa di Stable Diffusion, ma più piccola. DiT
viene addestrato su fotografie con il lato dimezzato, e per questo la scheda ha
32 caselle per lato invece di 64. In ogni casella restano quattro numeri: i
quattro valori con cui l'archivista descrive quella piccola porzione del
quadro.

Dal Vision Transformer sappiamo come trasformare una griglia in una frase: la
si taglia in tessere, come un mosaico, e le tessere si dispongono in fila come
se fossero parole. Qui ogni tessera è un quadrato di 2 caselle per lato,
quindi per lato ne entrano $32 : 2 = 16$, e in tutto $16 \times 16 = 256$: una
"frase" di 256 parole.

Mettendo le tessere in fila, però, si perderebbe l'informazione sul punto della
griglia in cui ciascuna si trovava. Per questo a ogni tessera si attacca
un'etichetta che dice da quale riga e da quale colonna proviene.

La grandezza delle tessere si può scegliere. [Con tessere di 4 caselle per
lato le parole sarebbero 64 invece di 256, e leggerle costerebbe quattro volte
meno]{.pt-matita}: quasi tutto il lavoro, infatti, si fa tessera per tessera,
mentre i confronti fra coppie di tessere, con frasi così corte, pesano poco.
Con questa scelta si decide quanto lavoro chiedere alla rete che leggerà le
tessere.

Il resto del lavoro si svolge nella torre del capitolo sui Transformer, fatta
di piani che in gergo si chiamano blocchi. Le tessere prendono il posto che là
avevano le parole: sono duecentocinquantasei in fila. Di piano in piano
ciascuna porta con sé i propri appunti: una lista di numeri che ha sempre la
stessa lunghezza. A ogni piano ogni tessera guarda *tutte* le altre, e poi
rielabora i propri appunti. Per capire quanto rumore c'è sull'orecchio del
gatto, ad esempio, è utile guardare anche la tessera con la coda, che sta
dall'altra parte della scheda. All'ultimo piano ogni tessera restituisce la
propria porzione di rumore stimato, e le porzioni ricomposte formano la mappa
completa. La torre nel suo insieme *è* dunque il restauratore, e quella mappa
è la sua risposta a ogni passo di pulitura.

Rispetto alla U-Net la differenza è di principio. Le convoluzioni, il modo di
guardare tipico delle reti di visione, davano per costruzione la precedenza
alle caselle vicine. Il Transformer non privilegia nessuna tessera: dove
convenga guardare lo impara durante l'addestramento, tessera per tessera.

`````

`````{tab} Superiore

L'ingresso è il latente rumoroso $\mathbf{z}_t \in \mathbb{R}^{32 \times 32
\times 4}$ (immagini $256 \times 256$ compresse dal VAE con fattore $f = 8$).
Il *patchify* lo suddivide in patch quadrate di lato $p$ e proietta
linearmente ciascuna in un embedding di dimensione $d$. Si ottiene così una
sequenza di $N = (32/p)^2$ token, a cui si somma un positional encoding
(sinusoidale bidimensionale, fisso) che ne registra la posizione nella griglia.
Il numero dei token si indica con $N$ perché $T$ designa già il numero di passi
di diffusione; l'articolo fa il contrario, chiama $T$ i token e $N$ il numero
di strati, e le sue tabelle vanno lette tenendo presente questo scambio. Segue
una pila di blocchi Transformer del tutto standard (multi-head self-attention
più MLP, con residual e layer normalization, come nel capitolo sui
Transformer). Una testa lineare finale ricostruisce da ogni token la sua patch
di rumore stimato (nel DiT originale, anche i parametri della covarianza), e
le patch si riassemblano in un tensore della stessa forma dell'ingresso. La
rete resta dunque una $\boldsymbol{\epsilon}_\theta(\mathbf{z}_t, t)$: cambia
soltanto ciò che ha dentro.

Il lato $p$ della patch è l'iperparametro che regola il calcolo: con $p = 2$ i
token sono $N = 256$, con $p = 4$ sono 64, con $p = 8$ sono 16. [Dimezzare $p$
quadruplica i token e, a parità di parametri, il costo di una
passata]{.pt-matita}. Ad esempio, nell'articolo il modello di dimensione XL
passa da 29,1 Gflops con $p = 4$ a 118,6 con $p = 2$, cioè cresce di un fattore
$4{,}08$ e non di più. A queste lunghezze di sequenza, infatti, il termine
quadratico dell'attenzione è presente ma piccolo. Per blocco pesa $2N^2 d$,
contro i $12Nd^2$ delle proiezioni e dell'MLP, cioè in rapporto $N/(6d)$. Per
DiT-XL/2, dove la larghezza è $d = 1152$, il termine quadratico vale $256/(6
\cdot 1152) \approx 3{,}7\%$ di quello lineare, e quindi il $3{,}6\%$ del
totale. Il rapporto però cresce con il quadrato del lato dell'immagine. Alla
stessa larghezza, con $512$ pixel $N$ sale a $1024$ e il termine quadratico al
$15\%$ di quello lineare, mentre con $1024$ pixel arriva al $59\%$. A quel
punto il termine quadratico diventa il vincolo: è lo stesso problema da cui era
partito il {doc}`capitolo sull'attenzione lineare
</AttenzioneLineare/overview>`. Dal lato della patch viene anche la
nomenclatura dell'articolo: quattro dimensioni (DiT-S, B, L, XL) per tre lati
della patch (/8, /4, /2), per un totale di dodici modelli, che sono quelli
dell'esperimento di scala.

`````

## Il condizionamento entra dalle manopole: adaLN-zero

Alla rete mancano ancora due informazioni, che l'immagine non contiene: *a che
punto* del processo sta lavorando (il numero del passo) e *che cosa* deve
disegnare (nel DiT originale la categoria dell'oggetto, nei suoi discendenti
un testo). Insieme, queste informazioni prendono il nome di
**condizionamento** (*conditioning*): orientano il lavoro della rete senza far
parte di ciò su cui la rete lavora. Il nome viene dalla probabilità
condizionata, e il legame è letterale, perché ciò che la rete impara è la
distribuzione delle immagini *data* la richiesta.

Nella U-Net il numero del passo entrava in modo semplice, come un'etichetta
attaccata all'immagine. Con le tessere in fila le strade possibili sono più
d'una, e Peebles e Xie le mettono a confronto. Le due informazioni si
potrebbero aggiungere alla sequenza come token in più, oppure la rete potrebbe
consultarle a parte, come Stable Diffusion consulta la richiesta scritta.
Prevale una terza soluzione, chiamata **adaLN-zero**, che ottiene la qualità
migliore con meno calcolo: [il condizionamento non entra come token nella
sequenza, ma modula la normalizzazione di ogni blocco]{.pt-matita}. Il nome è
una sigla: *LN* è la
*layer normalization*, l'operazione con cui il Transformer, prima di ogni
sotto-strato, riporta ciascun token a media zero e varianza uno, e poi lo
riscala con un guadagno e uno spostamento appresi. Il prefisso *ada* sta per
adattiva, perché guadagno e spostamento diventano funzioni del condizionamento
invece di essere parametri fissi. Infine *zero* indica il modo in cui la rete
parte, cioè l'inizializzazione.

`````{tab} Elementare

La torre ha una regia, e a ogni piano c'è un tecnico che la ascolta in
auricolare. La regia non suggerisce parole da aggiungere alla frase: dà
istruzioni di *regolazione*. Il messaggio è lo stesso per tutti, ma ogni
tecnico ne ricava ciò che serve al proprio piano. Ogni piano ha due metà:
nella prima ogni tessera guarda le altre, nella seconda rielabora i propri
appunti. Ciascuna metà ha tre manopole, distribuite fra i suoi due capi,
l'ingresso e l'uscita. Le due manopole all'ingresso dicono quanto alzare o
abbassare il volume di ciò che arriva e di quanto spostarne il tono:
cambiano il materiale che quella metà riceve da leggere. La terza sta
all'uscita, e dice quanta parte di ciò che la metà ha prodotto va aggiunta a
quello che c'era prima. A fondo scala la metà interviene a piena forza; a zero
il suo lavoro resta nel cassetto, e il segnale in arrivo prosegue intatto.

Le istruzioni dipendono dal momento e dal soggetto: non sono le stesse ai primi
passi della pulitura, quando la scheda è quasi tutta rumore, e agli ultimi
ritocchi, e non sono le stesse per un gatto e per un faro.

Il "-zero" del nome è un accorgimento pratico. Il primo giorno di
addestramento tutte le manopole d'uscita sono a zero, e quindi nessun piano
modifica niente. I piani lavorano comunque, ma nessuno li ascolta, ed è da qui
che imparano: a fine giornata si misura quanto sarebbe servito dare retta a
ciascuno, e ogni piano alza la propria manopola di conseguenza. Può sembrare
pigrizia, ma è il modo più stabile di cominciare, perché nessun piano rovina il
lavoro degli altri prima di aver imparato il proprio.

ControlNet, nella {doc}`sezione su Stable Diffusion
</ModelliDiffusione/stable-diffusion>`, usa lo stesso trucco delle manopole a
zero per affiancare l'apprendista al restauratore: un pezzo nuovo che
all'inizio tace, e che impara da quanto sarebbe servito ascoltarlo.

`````

`````{tab} Superiore

Nella layer normalization il guadagno e il bias sono appresi e uguali per tutti
gli input; l’adaptive layer norm (adaLN) li rende *funzioni del
condizionamento*. Ogni blocco ha un proprio MLP, che riceve $\mathbf{c} =
\mathrm{emb}(t) + \mathrm{emb}(y)$ (embedding sinusoidale del passo più
embedding della classe) e produce, per ciascuno dei due sotto-strati, tre
vettori $(\boldsymbol{\beta}_c, \boldsymbol{\gamma}_c, \boldsymbol{\alpha}_c)$:

$$
\mathrm{adaLN}(\mathbf{h}) = (1 + \boldsymbol{\gamma}_c) \odot
\mathrm{LN}(\mathbf{h}) + \boldsymbol{\beta}_c,
\qquad
\mathbf{x} \leftarrow \mathbf{x} + \boldsymbol{\alpha}_c \odot
\mathrm{Sottostrato}\big(\mathrm{adaLN}(\mathbf{x})\big),
$$

dove $\mathbf{h}$ e $\mathbf{x}$ indicano lo stesso oggetto, la
rappresentazione di un token in ingresso al sotto-strato;
$\mathrm{Sottostrato}$ è l'attenzione o l'MLP del blocco; $\mathrm{LN}$ è la
normalizzazione *senza* parametri appresi; $\boldsymbol{\gamma}_c$ e
$\boldsymbol{\beta}_c$ sono la scala e la traslazione dettate dal
condizionamento; $\odot$ è il prodotto elemento per elemento;
$\boldsymbol{\alpha}_c$, infine, è un *gate* che dosa il contributo del
sotto-strato prima della somma residua. Il pedice $c$ indica la provenienza
dal condizionamento:
$\boldsymbol{\alpha}_c, \boldsymbol{\beta}_c, \boldsymbol{\gamma}_c$ non hanno
nulla a che vedere con $\alpha_t$ e $\beta_t$, che indicano lo schedule del
rumore.

Il suffisso *zero* riguarda l'inizializzazione. Basta azzerare
$\boldsymbol{\alpha}_c$: con il gate a zero il ramo residuo non contribuisce,
e il blocco è l’identità qualunque valore assumano scala e traslazione.
L'articolo dichiara di azzerare questo vettore, mentre l'implementazione di
riferimento, per comodità, azzera l'intero ultimo strato dell'MLP. La
differenza non ha conseguenze visibili, perché finché
$\boldsymbol{\alpha}_c = 0$ il gradiente di scala e traslazione è nullo, e a
muoversi è soltanto il gate. Il gradiente del gate, invece, non è nullo:
canale per canale, vale il prodotto scalare sui token fra ciò che il
sotto-strato ha prodotto e la direzione in cui l'uscita andrebbe spostata. Il
blocco impara quanto aprirsi pur non contribuendo ancora, e la rete, i cui
blocchi partono dall'identità, riceve gradiente su tutti i gate insieme.

Nell'implementazione di riferimento questo accade dal secondo passo, perché
anche lo strato d'uscita parte da zero, e al primo passo si muove soltanto
quello. Nel `MiniDiT` di «Un DiT in miniatura», che non azzera lo strato
d'uscita, accade già dal primo passo, come mostra la sua ultima stampa.

L'idea di modulare le normalizzazioni ha un precedente illustre, già
incontrato: l'AdaIN con cui StyleGAN {cite}`karras2019style` inietta lo stile
nel generatore.

Nelle ablazioni dell'articolo adaLN-zero supera sia i token in-context sia la
cross-attention, e richiede meno calcolo di entrambi: $118{,}6$ Gflops contro i
$119{,}4$ dell'in-context e i $137{,}6$ della cross-attention, cioè il sedici
per cento in più. In Gflops la modulazione aggiunge quindi quasi niente, perché
è fatta di vettori e non di token che partecipano all'attenzione. In parametri,
al contrario, il suo peso è considerevole: gli MLP di modulazione sono $226$
dei $675$ milioni di DiT-XL/2, cioè un terzo della rete. Le ablazioni, poi,
confrontano i modelli a parità di passi di addestramento, non a parità di
parametri.

`````

## Più lavoro, più qualità (e non conta come)

Del lavoro di Peebles e Xie ha fatto scuola un risultato che conta più del
punteggio ottenuto dal loro modello migliore. I due autori non costruiscono un
DiT solo, ma dodici, di
dimensioni diverse, e li ordinano secondo il calcolo che richiedono, non
secondo la loro grandezza. In quell'ordine la qualità delle immagini migliora
con una regolarità notevole e, purché le tessere non siano troppo grandi, non
importa *da dove* venga quel calcolo, se da una rete più grande o da tessere
più piccole. Il fenomeno richiama le leggi di
scala viste per i modelli di linguaggio (le regolarità con cui la qualità di
un modello cresce al crescere della sua dimensione, dei suoi dati e del
calcolo speso) {cite}`kaplan2020scaling,hoffmann2022training`.

Le grandezze misurate sono tre. Il calcolo si conta in Gflops, i miliardi di
operazioni necessari per una passata della rete, dall'ingresso all'uscita. La
dimensione si conta in parametri, i numeri interni della rete. La qualità,
infine, si misura con il FID, una distanza fra l'insieme delle immagini
generate e quello delle immagini vere: più è basso, migliori sono le immagini.

Da questo risultato non segue che l'architettura abbia smesso di contare: è la
conclusione più facile da trarre, ed è sbagliata. Lo stesso lavoro contiene
anche delle *ablazioni* (gli esperimenti in cui si cambia un solo componente
e se ne osserva l'effetto). Quelle sul modo di far entrare il condizionamento
mostrano che questa scelta incide sensibilmente sulla qualità, e adaLN-zero
vince il confronto con meno calcolo delle altre due soluzioni. Le due
affermazioni sono compatibili, purché le si enunci con precisione: [fra
modelli costruiti tutti allo stesso modo, il calcolo predice la qualità meglio
della sola dimensione o del solo numero di tessere]{.pt-matita}.

In cima alla curva c'è il modello più grande con le tessere più piccole, che
nell'articolo si chiama DiT-XL/2: XL è la dimensione della rete, e 2 il lato
della tessera, misurato in caselle del latente. È un Transformer da 675
milioni di parametri che genera immagini a partire dalla categoria richiesta
(«un cane», «un faro»). Con la classifier-free guidance e dopo sette milioni
di passi di addestramento, il modello raggiunge un FID di $2{,}27$ su ImageNet
$256\times256$. È il punteggio migliore fra i modelli di diffusione allora
noti, alla pari con quello della GAN più forte del momento, StyleGAN-XL
($2{,}30$).

Per confronto, il modello di diffusione latente di Rombach e colleghi
{cite}`rombach2022high` si fermava a $3{,}60$ con $103{,}6$ Gflops, contro i
$118{,}6$ di DiT, mentre la U-Net sui pixel di Dhariwal e Nichol
{cite}`dhariwal2021diffusion` arrivava a $3{,}94$ con 742 Gflops, e a $4{,}59$
con 1120 nella versione a stadio unico.

La U-Net, dunque, non era essenziale. Il suo vantaggio di partenza (sapere per
costruzione che i pixel vicini contano più di quelli lontani) si può compensare
con dati e calcolo, e a calcolo quasi pari il Transformer ottiene un FID
migliore. Il lavoro non misura, però, se il vantaggio del Transformer cresca
con la scala, perché traccia una curva di scala soltanto per i DiT. È la stessa
vicenda già vista nel {doc}`capitolo sui Transformer
</Transformers/overview>`, dove le reti di visione classiche avevano ceduto il
passo ai Vision Transformer, e che ora si ripete dentro la diffusione.

`````{tab} Elementare

Questo risultato è prezioso perché rende prevedibile il miglioramento: se sai
di quanto migliorano le immagini quando raddoppi il lavoro, sai anche, prima di
spendere i soldi, se conviene raddoppiarlo.

Le torri sono dodici, tutte costruite per lo stesso compito: quattro grandezze
di torre per tre modi di tagliare il mosaico. Più la torre è grande, più lunghi
sono i suoi appunti e, di solito, più piani ha; più le tessere sono piccole,
più ne entrano a ogni piano.

Ora ordinale secondo il lavoro che fanno, e non secondo la grandezza: il lavoro
è il numero di operazioni che servono per far passare un'immagine dall'ingresso
all'uscita. In quell'ordine i risultati migliorano quasi in linea retta. Che
chi lavora di più faccia meglio sarebbe ovvio; la sorpresa è che non conta come
quel lavoro sia distribuito. Una torre piccola che legge molte tessere e una
torre grande che ne legge poche, se fanno la stessa quantità di lavoro,
arrivano più o meno allo stesso risultato. Peebles e Xie portano come esempio
proprio una coppia così.

Le due scelte a tua disposizione, la grandezza della torre e la misura delle
tessere, diventano una sola davanti al risultato, ma restano due davanti al
computer: una torre grande e una fila lunga di tessere non gli chiedono la
stessa memoria né la stessa attesa. Conviene allora fare la scelta più adatta
alla propria macchina, sapendo che a decidere il risultato sarà il totale.

La regola ha però un limite, e nei dati si vede bene. Se le tessere si
tagliano ancora più grosse, di otto caselle per lato, ne restano quattro per
lato e sedici in tutto: una fila cortissima, in cui ciascuna tessera ha poco
da guardare. Quelle torri restano indietro anche quando fanno lo stesso lavoro
delle altre, e per questo la regola vale finché le tessere restano piccole.

Detta così, la regola sembra dire che il modo di costruire le torri non conti
più, ma non è così. La stessa ricerca mostra che, *a parità di lavoro*, il
modo di dare le istruzioni alla torre (la regia con l'auricolare, rispetto
alle alternative scartate) cambia parecchio il risultato. Le due cose
convivono: una volta scelto un buon modo di costruire la torre, da lì in poi
conta quanto la fai lavorare.

`````

`````{tab} Superiore

L'affermazione va delimitata, perché appartiene al tipo di regolarità che si
tende a generalizzare troppo in fretta. La correlazione fra Gflops e qualità è
misurata su una sola famiglia di modelli (i dodici DiT), su un solo compito
(la generazione condizionata alla classe), a quattrocentomila passi di
addestramento e senza guida. Il risultato principale del lavoro si colloca
fuori da quella curva per due ragioni che valgono insieme, e l'errore più
comune è citarne una sola. È ottenuto *con* la classifier-free guidance, e su
un modello addestrato fino a sette milioni di passi, cioè diciassette volte e
mezzo i passi usati per la curva.

Ciò che resta, e che ha superato la prova del tempo, è un enunciato più
modesto di quello forte («non importa da dove venga il calcolo»), ma più
utile: fissato il disegno del blocco, i Gflops
predicono la qualità meglio del numero di parametri. L'articolo misura fra
Gflops e FID una correlazione forte, pari a $-0{,}93$, ma una correlazione
forte ammette eccezioni. Le eccezioni sono i modelli con patch di lato otto,
un terzo della famiglia. A Gflops quasi uguali ($1{,}41$ contro $1{,}42$)
DiT-S/4 ottiene $100{,}4$ e DiT-B/8 $122{,}7$. Il caso più netto è DiT-XL/8,
che richiede il ventidue per cento di Gflops in più di DiT-S/2 e resta
trentotto punti di FID più indietro ($106{,}4$ contro $68{,}4$). La coppia che
l'articolo porta come esempio, DiT-S/2 contro DiT-B/4 ($68{,}40$ e
$68{,}38$), è fra quelle che si equivalgono.

Restano due delimitazioni che riguardano gli iperparametri. La prima è che
l'esperimento non separa profondità e larghezza, perché le quattro dimensioni
del modello le fissano insieme seguendo le configurazioni del Vision
Transformer. Ciò che viene messo a confronto, quindi, è la dimensione del
modello con il lato della patch. La seconda è che profondità, larghezza e lato
della patch non si equivalgono in memoria né in latenza. Ne segue che la regola
si presta alla pianificazione meno di quanto prometta l'enunciato forte. Dentro
la parte della famiglia in cui la regola vale, e soltanto lì, si sceglie
l'iperparametro più conveniente per l'hardware disponibile, sapendo che a
decidere la qualità sarà il totale dei Gflops.

`````

## Dal fotogramma al minuto: la diffusione sui video

La generazione di video mostra che la storia di DiT conta anche fuori dai
laboratori. Il 15 febbraio 2024 OpenAI presenta **Sora**, un modello che
genera, a partire da una descrizione scritta, filmati lunghi fino a un minuto.
Lo accompagna un rapporto tecnico dal titolo programmatico, *Video generation
models as world simulators*, cioè «i modelli che generano video come
simulatori del mondo» {cite}`brooks2024video`.

Sull'architettura il rapporto dice poco, ma in modo preciso: Sora «è un
diffusion transformer». Una rete comprime i video in rappresentazioni latenti,
come il VAE fa con le fotografie in Stable Diffusion. I latenti vengono poi
tagliati in **tessere spazio-temporali** (*spacetime patches*), che si
estendono nello spazio *e nel tempo*: ciascuna è un piccolo quadrato di
immagine seguito per un breve tratto di tempo. Le tessere vengono messe in fila
e date a un Transformer, come nel caso delle immagini. [L'impostazione di DiT
viene così estesa di una dimensione: dove il Vision Transformer suddivideva
un'immagine, qui si suddivide un blocco di fotogrammi]{.pt-matita}.
L'addestramento avviene su video e immagini di durate, risoluzioni e
proporzioni diverse.

Secondo il rapporto, inoltre, la qualità cresce «sensibilmente» al crescere del
calcolo impiegato nell'addestramento. Il confronto mostrato riguarda lo stesso
modello addestrato con il calcolo di base, poi con quattro volte tanto, poi con
trentadue volte tanto. Questo calcolo si misura in modo diverso rispetto ai
dodici DiT. Per i DiT si contavano le operazioni di una sola passata, e la
qualità era un numero, il FID; qui si conta il calcolo speso
nell'addestramento, e i tre filmati si confrontano a occhio. Sono due facce
della stessa regolarità, le leggi di scala dei modelli di linguaggio,
misurate lungo due assi diversi.

Il rapporto *non* dice quanti parametri abbia il modello, su quali dati sia
stato addestrato né come sia fatto nel dettaglio. È un documento aziendale,
con dimostrazioni scelte da chi lo ha scritto, e non un articolo scientifico
controllato da altri ricercatori prima della pubblicazione.

Il titolo sostiene una tesi che il rapporto stesso indebolisce, perché ammette
che il modello non riproduce correttamente la fisica di molte interazioni
elementari. L'esempio scelto è un bicchiere di vetro che si rompe, e nel
filmato mostrato non si comporta come un bicchiere reale. Generare video
credibili significa aver *capito* il mondo, o soltanto averne imparato le
apparenze? È
la domanda della {doc}`sezione sui simulatori del mondo
</WorldModels/simulatori-e-dibattito>`, dove i video generativi sono discussi
come candidati simulatori. Sul piano dell'architettura, invece, il bilancio è
chiaro: le tessere del Vision Transformer, passate attraverso DiT, sono
arrivate fino alla generazione di filmati.

## Due corsie e linee dritte: MM-DiT e rectified flow

Nel 2024 l'architettura DiT arriva anche ai principali modelli che generano
immagini su richiesta. Patrick Esser, Robin Rombach e il resto del gruppo di
Stable Diffusion pubblicano il lavoro su cui si basa **Stable Diffusion 3**
{cite}`esser2024scaling`, presentato a ICML 2024 e premiato fra i migliori
articoli della conferenza. Le novità sono tre, e le vediamo in ordine di
profondità crescente.

La prima novità è l'architettura, chiamata **MM-DiT** (*multimodal DiT*, dove
le due modalità sono il testo e l'immagine), e riguarda il rapporto fra le
due. In Stable Diffusion il testo restava esterno alla rete di diffusione. A
leggerlo era la rete di CLIP {cite}`radford2021learning`, un modello del
{doc}`capitolo su visione e linguaggio </VisioneLinguaggio/overview>`
addestrato a mettere in corrispondenza immagini e didascalie. CLIP
trasformava la richiesta, una volta per tutte, in una sequenza di vettori, e
da quel momento la U-Net poteva soltanto *consultarla* tramite
cross-attention: l'informazione andava in un solo senso.

[In MM-DiT il testo e l'immagine diventano due sequenze di token alla
pari]{.pt-matita}: due corsie, ciascuna con i propri pesi, che si incontrano
nell'attenzione, così che a ogni blocco i token del testo guardino le tessere
dell'immagine e viceversa. La famiglia di modelli arriva fino a 8 miliardi di
parametri, e anche qui il comportamento al crescere della scala è regolare e
prevedibile. L'impostazione ha fatto scuola: la riprende, fra gli altri, FLUX
(2024), sviluppato dal gruppo degli autori originali di Stable Diffusion.

`````{tab} Elementare

Torniamo al restauratore, che ha sul tavolo la commissione del cliente. In
Stable Diffusion il rapporto fra i due era a senso unico: la commissione era
scritta una volta per tutte, il restauratore la consultava quando gli serviva,
e la commissione non cambiava mai. Somigliava a un consulente che resta fuori
dalla stanza, parla solo quando lo interrogano e non sente quello che succede
sul tavolo.

MM-DiT fa entrare il consulente nella stanza. Le parole della richiesta e le
tessere dell'immagine siedono in due file allo stesso tavolo, e a ogni piano
della torre si guardano a vicenda. Le tessere guardano le parole, come in
Stable Diffusion il restauratore consultava la commissione, ma ora anche le
parole guardano le tessere: la parola «acquerello» può così accorgersi di che
cosa sta succedendo davvero nel disegno, e regolarsi di conseguenza. Ciascuna
delle due file conserva i propri strumenti, perché elaborare parole ed
elaborare tessere non è lo stesso lavoro; ma le file si parlano alla pari.

La regia con l'auricolare resta: a ogni piano continua a dire a che punto
della pulitura si è arrivati e quale aspetto generale deve avere il quadro.
Quell'aspetto generale è la richiesta riassunta in pochi numeri, che è cosa
diversa dalle sue parole una per una. Le parole per esteso adesso siedono
nell'altra fila al tavolo, e non passano dall'auricolare.

`````

`````{tab} Superiore

Le due corsie hanno pesi separati per ciascuna modalità (proiezioni e MLP
distinti) e condividono soltanto l'operazione di attenzione, calcolata sulla
concatenazione delle due sequenze:

$$
\mathrm{softmax}\!\left(
\frac{[\mathbf{Q}_{\mathrm{img}};\mathbf{Q}_{\mathrm{txt}}]\,
[\mathbf{K}_{\mathrm{img}};\mathbf{K}_{\mathrm{txt}}]^\top}{\sqrt{d_k}}
\right)[\mathbf{V}_{\mathrm{img}};\mathbf{V}_{\mathrm{txt}}],
$$

dove ogni matrice è proiettata con i pesi della propria modalità e
$[\,\cdot\,;\,\cdot\,]$ concatena le righe, cioè le posizioni. La matrice dei
punteggi si divide in quattro blocchi: i due sulla diagonale sono l'attenzione
di ciascuna modalità su sé stessa, i due fuori diagonale l'attenzione del testo
sull'immagine e dell'immagine sul testo. Il costo cresce con il quadrato della
lunghezza totale. La combinazione di pesi separati e attenzione comune
distingue MM-DiT sia da un Transformer unico sui token concatenati, che
tratterebbe testo e immagine come se avessero la stessa statistica, sia dalla
cross-attention di Stable Diffusion, dove il flusso è unidirezionale e gli
embedding del testo restano quelli fissati dall'encoder. Il condizionamento al
passo e a un riassunto globale della richiesta resta affidato ad adaLN, come
nel DiT originale; cambia il ruolo del testo, che non è più soltanto
condizionamento, ma una delle due sequenze elaborate.

`````

La seconda novità è la meno appariscente, e riguarda il VAE anziché la rete di
diffusione: il latente passa da 4 a 16 canali, cioè da quattro a sedici numeri
per ogni posizione della griglia. La modifica corregge direttamente il problema
discusso a proposito di Stable Diffusion, cioè il limite massimo che il
compressore impone alla qualità finale. A parità di compressione spaziale,
infatti, più canali danno una ricostruzione nettamente migliore: nel lavoro di
Esser e colleghi il FID di ricostruzione dell'autoencoder scende da $2{,}41$
con quattro canali a $1{,}06$ con sedici. È una delle ragioni per cui le
scritte e i dettagli fini smettono di essere il difetto caratteristico della
famiglia. Il VAE era stato presentato come un accorgimento per risparmiare
calcolo; quei due numeri misurano quanto pesasse anche sulla qualità.

La terza novità riguarda il modo stesso di passare dal rumore all'immagine.
Stable Diffusion 3 abbandona la catena di rumore di DDPM per il **flusso
rettificato** (*rectified flow*) {cite}`liu2023rectified`, una variante
particolare di una famiglia di metodi più generale, il *flow matching* di
Yaron Lipman e colleghi {cite}`lipman2023flow`, già presentato nella
{doc}`sezione dedicata </ModelliDiffusione/flow-matching>`. Rispetto alla
catena di DDPM, cambia il numero di passi necessari per andare dal rumore
all'immagine.

```{figure} ../figures/flow-matching-traiettorie-dritte.svg
:name: fig-traiettorie-dritte
:alt: "Due percorsi fra gli stessi due estremi, un cerchio «rumore» a sinistra e un cerchio «dati, immagine» a destra. In alto, in terracotta, quello della diffusione: una linea che serpeggia, con nove puntini a segnare le fermate. In basso, in teal, quello del flow matching: una freccia dritta con quattro sole fermate."
:width: 92%

Stessi estremi, due strade. Su una linea dritta si può camminare a grandi
falcate senza uscire di strada; su una tortuosa no, e i passi devono essere
tanti e piccoli.
```

La {numref}`fig-traiettorie-dritte` mostra la differenza e indica dove sta il
guadagno: nel tempo necessario per produrre l'immagine, non nella sua qualità.
Il numero di passi dipende soprattutto da quanto la traiettoria è curva, e
meno da quanto la meta è lontana: su una retta un solo passo arriva dove deve
arrivare. Raddrizzare la traiettoria, quindi, non cambia il punto di arrivo,
ma il numero di volte in cui bisogna interrogare la rete sulla direzione da
prendere.

`````{tab} Elementare

Il restauratore va dal rumore all'immagine in mille tappe brevi, lungo una
strada che serpeggia. La direzione da prendere cambia di continuo, perché il
sentiero tracciato all'andata dalla catena di rumore è già curvo di suo, e il
rimescolamento a ogni tappa lo scuote ancora. Per questo le tappe devono
essere tante e corte: chi mantiene la stessa direzione troppo a lungo esce di
strada.

Stable Diffusion 3 prende invece la strada del flusso rettificato, quella della
{doc}`sezione sul flow matching </ModelliDiffusione/flow-matching>`: una linea
dritta fra la scheda tutta rumore e la scheda dell'immagine finita. Alla rete
si insegna una cosa sola: in ogni punto della linea, *in quale direzione si va
verso il rumore* e con quale velocità. Per generare si cammina nella direzione
opposta.

Seguiamo un numero solo. Non è un pixel, perché qui i pixel non si toccano: è
uno dei numeri di una casella della scheda, su un intervallo che per comodità
prendiamo da 0 a 1. Nella scheda tutta rumore vale 0,2, nella scheda
dell'immagine finita vale 0,8, e a metà strada vale la media, 0,5. Il valore,
quindi, sale sempre, e la differenza fra i due estremi dice di quanto sale in
tutto: $0{,}8 - 0{,}2 = 0{,}6$. Se decidiamo di percorrere la strada in dieci
tappe, ogni tappa sale della stessa quantità, $0{,}6 : 10 = 0{,}06$. Quella
salita, cioè la direzione in cui si cammina, è la stessa dall'inizio alla fine,
perché la strada è dritta. La rete, che guarda verso il rumore, la indica al
contrario, come una discesa di 0,6: per generare basta cambiare il segno.

Su una strada così non serve fermarsi mille volte a ricontrollare la mappa, e
nemmeno il centinaio di fermate delle scorciatoie: bastano poche decine di
fermate. La
strada, però, è dritta solo per modo di dire, come si è visto con il flusso
rettificato: le strade che la rete impara sono la media di milioni di linee
che si incrociano, e per questo curvano un po’. È la differenza fra un
tornante di montagna e una provinciale con qualche curva. Raddrizzarle ancora,
ripetendo l'addestramento sulle coppie che la rete stessa collega,
permetterebbe di arrivare con una fermata sola; Stable Diffusion 3 non lo fa,
e si ferma a qualche decina.

`````

`````{tab} Superiore

Al posto dell'indice intero dei passi della catena si fissa un tempo continuo
$t \in [0, 1]$, con il dato pulito a $t = 0$ e il rumore puro a $t = 1$,
coerentemente con il verso adottato per la diffusione (Liu e colleghi usano il
verso opposto, quindi chi legge il loro articolo deve rovesciare la scala).
Ogni dato si collega poi al rumore con un’interpolazione lineare:

$$
\mathbf{x}_t = (1 - t)\,\mathbf{x}_0 + t\,\boldsymbol{\epsilon},
\qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$

dove $\mathbf{x}_0$ è un dato del training set (in Stable Diffusion 3 un
latente, cioè lo stesso oggetto che nella diffusione latente si scrive
$\mathbf{z}$) ed $\boldsymbol{\epsilon}$ è il rumore gaussiano. Lungo questo
segmento la velocità è costante: $\mathrm{d}\mathbf{x}_t/\mathrm{d}t =
\boldsymbol{\epsilon} - \mathbf{x}_0$. Il campo appreso punta dunque *verso il
rumore*, e la generazione lo percorre all'indietro: nel verso della
generazione la velocità va presa con il segno opposto. Il modello
$\mathbf{v}_\theta(\mathbf{x}_t, t)$ viene addestrato a stimare la velocità del
segmento:

$$
\mathcal{L}_{\mathrm{CFM}} = \mathbb{E}_{\mathbf{x}_0,\, \boldsymbol{\epsilon},\, t}
\Big[\, \big\lVert \mathbf{v}_\theta(\mathbf{x}_t, t) - (\boldsymbol{\epsilon} - \mathbf{x}_0) \big\rVert^2 \,\Big],
$$

dove $\mathbf{v}_\theta$ è il campo di velocità appreso, con parametri
$\theta$, e il valore atteso è calcolato su un dato, un rumore e un istante
estratti a caso. L'obiettivo è quello condizionato, l'unico che si sa
calcolare, e ha la stessa struttura di «regressione con bersaglio noto» della
loss di DDPM, con la velocità al posto del rumore. Per generare si integra l'ODE
$\mathrm{d}\mathbf{x}/\mathrm{d}t = \mathbf{v}_\theta(\mathbf{x}, t)$ da $t =
1$ (rumore) a $t = 0$, per esempio con passi di Eulero. Come nel campionatore
DDIM, non c'è alcun termine stocastico; qui, però, il campo dell'ODE è appreso
direttamente, e non ricavato a posteriori da un predittore di rumore.

Perché bastano meno passi? Il campo appreso in un punto è la media delle
velocità di tutte le coppie $(\mathbf{x}_0, \boldsymbol{\epsilon})$ le cui
interpolazioni passano per quel punto. Per questo le traiettorie marginali non
sono rette; risultano però molto meno curve di quelle dell'ODE associata alla
diffusione variance-preserving, e a parità di passi l'errore di
discretizzazione è più piccolo.

Il flow matching di Lipman e colleghi {cite}`lipman2023flow` mostra inoltre
che la famiglia dei cammini gaussiani è generale e comprende come caso
particolare i cammini della diffusione: DDPM diventa un punto in uno
spazio di scelte progettuali. Esser e colleghi {cite}`esser2024scaling`
confrontano sistematicamente le varianti e adottano il flusso rettificato, con
un campionamento di $t$ concentrato sugli istanti intermedi, che sono i più
difficili (una logit-normale centrata su $t = 0{,}5$). In pratica Stable
Diffusion 3 genera un'immagine in poche decine di passi.

Il *reflow*, cioè la rettificazione ripetuta, riaddestra il modello sulle
coppie generate, rende le traiettorie ancora più dritte e, nel lavoro di Liu e
colleghi, porta al passo singolo. Stable Diffusion 3 non lo applica: addestra
un flusso rettificato una volta sola.

`````

## Un DiT in miniatura

Come per la spirale di punti con cui abbiamo analizzato DDPM, il modo migliore
di capire l'architettura è costruirla in piccolo: un DiT completo ma in
miniatura, in cui un latente fittizio viene diviso in tessere, le
tessere attraversano i blocchi del Transformer con l'attenzione e la
modulazione del condizionamento, e alla fine il risultato viene ricomposto. Le
stampe da guardare sono quattro: la forma del risultato, il numero di
parametri, la prova che i parametri di modulazione partono da zero e l'elenco
di quelli che cominciano a muoversi per primi. Non c'è addestramento, perché
servirebbero i dati e ore di calcolo su GPU, ma tutte le misure tornano, e il
ciclo di addestramento sarebbe *lo stesso* visto per DDPM: cambia solo la rete
interrogata.

```python
import math
import torch
from torch import nn

torch.manual_seed(0)

def embedding_tempo(t, dim=128):
    """Embedding sinusoidale del passo t: da (B,) a (B, dim)."""
    freq = torch.exp(-math.log(10000.0) * torch.arange(dim // 2) / (dim // 2))
    ang = t.float().unsqueeze(1) * freq.unsqueeze(0)     # (B, dim/2)
    return torch.cat([ang.sin(), ang.cos()], dim=1)      # (B, dim)

class BloccoDiT(nn.Module):
    """Attenzione + MLP, con modulazione adaLN-zero dal condizionamento."""
    def __init__(self, d=128, teste=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False)  # LN "nuda"
        self.attn = nn.MultiheadAttention(d, teste, batch_first=True)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(),
                                 nn.Linear(4 * d, d))
        # dal condizionamento: shift, scale e gate per i due sotto-strati
        self.manopole = nn.Linear(d, 6 * d)
        nn.init.zeros_(self.manopole.weight)   # adaLN-ZERO: blocco = identita'
        nn.init.zeros_(self.manopole.bias)

    def forward(self, x, c):
        # x: (B, N, d) token del latente; c: (B, d) tempo + classe
        b1, g1, a1, b2, g2, a2 = self.manopole(c).chunk(6, dim=1)  # 6 x (B, d)
        h = self.norm1(x) * (1 + g1.unsqueeze(1)) + b1.unsqueeze(1)
        att, _ = self.attn(h, h, h, need_weights=False)
        x = x + a1.unsqueeze(1) * att            # gate a1: vale 0 all'inizio
        h = self.norm2(x) * (1 + g2.unsqueeze(1)) + b2.unsqueeze(1)
        x = x + a2.unsqueeze(1) * self.mlp(h)    # gate a2, idem
        return x

class MiniDiT(nn.Module):
    """DiT minimale: patchify, blocchi Transformer, patch di rumore in uscita."""
    def __init__(self, canali=4, lato=32, patch=2, d=128, blocchi=4, classi=10):
        super().__init__()
        self.canali, self.lato, self.patch = canali, lato, patch
        n_token = (lato // patch) ** 2                       # (32/2)^2 = 256
        self.patchify = nn.Conv2d(canali, d, kernel_size=patch, stride=patch)
        self.pos = nn.Parameter(torch.zeros(1, n_token, d))  # posizioni apprese
        self.emb_classe = nn.Embedding(classi, d)
        self.blocchi = nn.ModuleList([BloccoDiT(d) for _ in range(blocchi)])
        self.finale = nn.Linear(d, patch * patch * canali)   # token -> sua patch

    def forward(self, z, t, y):
        # z: (B, 4, 32, 32) latente rumoroso; t: (B,) passo; y: (B,) classe
        x = self.patchify(z)                     # (B, d, 16, 16)
        x = x.flatten(2).transpose(1, 2)         # (B, 256, d): i token
        x = x + self.pos
        c = embedding_tempo(t, x.shape[-1]) + self.emb_classe(y)   # (B, d)
        for blocco in self.blocchi:
            x = blocco(x, c)
        x = self.finale(x)                       # (B, 256, patch*patch*4)
        # ricompone le patch: l'uscita ha la stessa forma dell'ingresso
        B, g, p, C = z.shape[0], self.lato // self.patch, self.patch, self.canali
        x = x.view(B, g, g, p, p, C)             # (B, 16, 16, 2, 2, 4)
        x = x.permute(0, 5, 1, 3, 2, 4).reshape(B, C, self.lato, self.lato)
        return x                                 # (B, 4, 32, 32): rumore stimato

modello = MiniDiT()
z = torch.randn(2, 4, 32, 32)      # due latenti fittizi, come quelli del VAE
t = torch.randint(0, 1000, (2,))   # un passo di rumore per ciascuno
y = torch.randint(0, 10, (2,))     # una classe per ciascuno
print(modello(z, t, y).shape)      # torch.Size([2, 4, 32, 32])
print(sum(p.numel() for p in modello.parameters()))  # 1225616: ~1.2 milioni

# la verifica di adaLN-zero, che le due righe sopra non fanno: a pesi
# appena inizializzati ogni blocco deve essere l'identita', per qualunque c
blocco, x, c = modello.blocchi[0], torch.randn(2, 256, 128), torch.randn(2, 128)
print((blocco(x, c) - x).abs().max().item())   # 0.0

# e chi comincia a imparare: dopo un passo all'indietro, quali delle sei
# manopole del primo blocco (b1, g1, a1, b2, g2, a2) ricevono gradiente
modello(z, t, y).pow(2).mean().backward()
g = modello.blocchi[0].manopole.weight.grad.view(6, 128, 128).abs().sum((1, 2))
print([int(v > 0) for v in g])                 # [0, 0, 1, 0, 0, 1]: i due gate
```

Le ultime due stampe dicono più delle prime due. La prima mostra la forma del
risultato, e resterebbe identica anche togliendo tutti e quattro i blocchi, o
cambiando il passo e la classe: dice che le forme dei tensori sono
compatibili, non che il calcolo sia giusto. La seconda conta i parametri, e
almeno cambierebbe togliendo dei blocchi, ma non distingue una rete che
funziona da una rete rotta.

La terza stampa verifica la promessa di adaLN-zero. Poiché i parametri di
modulazione partono da zero, ogni blocco dovrebbe restituire il proprio
ingresso, qualunque sia il condizionamento: la differenza fra uscita e
ingresso deve essere zero, e la riga stampa zero. Chi scrive codice fa di
solito questo controllo a mente (in gergo si chiama *desk-check*); qui il
controllo è eseguibile, e se quello zero smette di uscire vuol dire che
l'inizializzazione si è rotta. La quarta stampa verifica l'altra metà della
promessa: dopo una passata all'indietro, dei sei parametri di modulazione del
primo blocco ricevono una correzione soltanto i due gate, quelli che dosano il
contributo del blocco. Gli altri quattro restano fermi finché i due gate sono
a zero, perché il lavoro del blocco non arriva ancora all'uscita.

Il DiT vero differisce dal nostro anzitutto nei numeri: nella configurazione
più grande ha 28 blocchi e una dimensione di 1152 per token, contro i nostri
4 e 128. Predice inoltre, accanto al rumore, anche quanta incertezza lasciare
attorno a ogni passo (i parametri della covarianza). Per indicare a ogni
tessera dove si trova nella griglia, infine, usa una tabella di posizioni
fissata in partenza, al posto dei nostri valori appresi. La logica, però, è la
stessa.

## Addestrare e usare

Addestrare questi modelli è fuori dalla portata di un singolo, e i costi
tendono a crescere. Già lo Stable Diffusion del 2022 richiedeva le
centocinquantamila ore di calcolo che conosciamo; i suoi successori, con
miliardi di parametri, ne richiedono un multiplo che nessuno dichiara, e su
Sora OpenAI non pubblica né costi né dimensioni. La scala, cioè la dimensione
dei modelli e il calcolo impiegato, è diventata parte del metodo, e le curve di
Peebles e Xie ne misurano il peso.

Usare un modello già addestrato, l'inferenza, è un'altra cosa: si scaricano i
pesi e li si fa girare sulla GPU di un computer da videogiochi, e il flusso
rettificato ha reso la generazione più veloce, non più lenta. L'asimmetria
vista per Stable Diffusion, per cui addestrare è cosa per pochi e usare è cosa
per molti, si è accentuata in entrambe le direzioni.

Nel 2015 la diffusione nasce da un'analogia termodinamica; nel 2024 genera un
minuto di video a partire da una frase. In mezzo non c'è un colpo di genio
isolato, ma quattro mattoni nati in campi diversi. L'autoencoder variazionale
è del 2014, ed era nato per generare immagini nuove, non per comprimerle: si
estraeva a caso un codice latente e lo si faceva decodificare. Qui gli tocca
il ruolo del compressore, e a generare provvede un'altra rete.

La U-Net è del 2015 ed era nata per le immagini al microscopio
{cite}`ronneberger2015u`. L'attenzione nasce nel 2014 per la traduzione
automatica {cite}`bahdanau2015neural` e diventa protagonista nel 2017
{cite}`vaswani2017attention`. Le tessere vengono dal Vision Transformer del
2021, nato per riconoscere il contenuto delle fotografie
{cite}`dosovitskiy2021image`. Tre di questi mattoni non erano nati per generare
immagini, e il quarto qui fa un altro lavoro. [Gruppi diversi, in anni diversi,
li hanno ricombinati con pazienza]{.pt-matita}, e in DiT uno dei quattro, la
U-Net, ha ceduto il posto al Transformer.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- DiT sostituisce la rete di visione con la torre del capitolo sui
  Transformer. La scheda dell'archivista si taglia in tessere, le tessere si
  mettono in fila come parole, e ogni tessera guarda tutte le altre, non
  soltanto le vicine. L'archivista e il lavoro sulle schede compresse restano
  quelli di Stable Diffusion.
- Le istruzioni (a che punto della pulitura si è arrivati, che cosa disegnare)
  non entrano nella conversazione fra le tessere: arrivano da una regia che
  ogni piano ascolta e traduce nelle proprie manopole. Il primo giorno le
  manopole d'uscita sono a zero, così ogni piano parte lasciando passare tutto,
  lavora senza che nessuno lo ascolti e impara strada facendo quanto farsi
  sentire.
- Il risultato che ha fatto scuola è questo: se si ordinano dodici modelli
  (quattro grandezze di torre per tre misure di tessera) secondo il lavoro che
  fanno, la qualità migliora quasi in linea retta, e non conta *come* quel
  lavoro sia distribuito, purché le tessere non si taglino troppo grosse.
  Questo non vuol dire che l'architettura non conti, perché a parità di lavoro
  il modo di dare le istruzioni cambia ancora molto il risultato. Vuol dire
  che, scelto un buon disegno, da lì in poi decide il calcolo.
- Sora applica lo stesso procedimento ai video, con tessere che si estendono
  nello spazio *e nel tempo*. Se questo basti a dire che il modello ha
  «capito» il mondo è la domanda del {doc}`capitolo sui World Model
  </WorldModels/overview>`.
- Stable Diffusion 3 introduce tre novità: mette testo e immagine allo stesso
  tavolo, invece di relegare il testo al ruolo di consulente; dà all'archivista
  quattro volte più spazio per le sue schede; sostituisce il sentiero tortuoso
  con una linea dritta, che si percorre a grandi falcate e quindi in molti
  passi di meno. La linea, però, è dritta solo per modo di dire: le strade che
  la rete impara sono la media di milioni di linee che si incrociano, e per
  questo qualche fermata serve ancora.
- Addestrare questi modelli resta un lavoro da centri di calcolo; usarli,
  invece, è alla portata di molti. E la loro storia è fatta di mattoni
  ricombinati, non di rivoluzioni improvvise.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- DiT {cite}`peebles2023scalable` sostituisce la U-Net con un Transformer: il
  latente si suddivide in patch che diventano token, come nel ViT
  {cite}`dosovitskiy2021image`, e l'attenzione prende il posto delle
  convoluzioni. Il VAE e la diffusione nel latente restano quelli di
  {cite}`rombach2022high`.
- Il condizionamento al passo $t$ e alla classe entra attraverso adaLN-zero:
  scala, traslazione e gate della layer norm sono generati da un MLP del
  condizionamento, uno per blocco, con inizializzazione a zero; a fare del
  blocco l'identità è il gate.
- Il risultato di scala: dentro la famiglia DiT la qualità cresce con i
  Gflops in modo regolare (correlazione $-0{,}93$), quasi indipendentemente da
  come siano distribuiti, e le leggi di scala {cite}`kaplan2020scaling`
  arrivano alla diffusione. Il «quasi» riguarda le patch di lato otto, che
  a parità di Gflops restano indietro di decine di punti di FID. Ciò non
  significa che l'architettura abbia smesso di contare: le ablazioni dello
  stesso lavoro mostrano che il disegno del blocco cambia ancora molto il
  risultato, e che il disegno vincente è anche fra i meno costosi in Gflops.
- Sora {cite}`brooks2024video` dichiara un diffusion transformer che opera su
  *spacetime patches* di video compressi, con una qualità che cresce con il
  calcolo speso nell'addestramento (un asse diverso da quello dei dodici DiT):
  è l'architettura DiT estesa al tempo. Se ciò faccia dei video generativi dei
  "simulatori di mondo" è la domanda del capitolo sui World Model.
- Stable Diffusion 3 {cite}`esser2024scaling` introduce tre cambiamenti:
  l'MM-DiT (testo e immagine come due flussi di token alla pari), il latente
  da 4 a 16 canali (che alza il limite di ricostruzione discusso per Stable
  Diffusion) e il passaggio al flusso rettificato {cite}`liu2023rectified`,
  della famiglia del *flow matching* {cite}`lipman2023flow`. Il flusso
  rettificato usa interpolazioni lineari fra dato e rumore, apprende una
  velocità per regressione e genera integrando un'ODE in poche decine di
  passi. Le traiettorie marginali, però, restano curve, e senza il *reflow* i
  passi non scendono a uno.
- L'addestramento resta un compito da data center, l'uso no: i pesi aperti e
  il latente compresso mantengono l'inferenza alla portata di una GPU
  domestica. La storia di questi modelli è una ricombinazione di componenti
  noti, non una rivoluzione improvvisa.
```

`````

Il procedimento si riassume in tre operazioni: comprimere, aggiungere rumore,
insegnare a toglierlo. L'abitudine di cercare nell'architettura nuova i
mattoni vecchi tornerà utile quando Sora ricomparirà
fra i {doc}`simulatori del mondo </WorldModels/simulatori-e-dibattito>`. Il
flusso rettificato riduce il numero di passi raddrizzando la traiettoria, cioè
cambiando il modello. La {doc}`sezione sui campionatori veloci
</ModelliDiffusione/campionatori-veloci>` pone la domanda inversa: di quanto si
può ridurre il numero di passi senza toccare il modello.
